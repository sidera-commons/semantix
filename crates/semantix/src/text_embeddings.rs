//! Ready-to-use local text-model and embedding package runners.

use std::{path::Path, sync::Arc};

use semantix_adapters::{HfTokenizerAdapter, TokenTensorType};
use semantix_core::{
    ExecutionTimings, ModelExecutor, ModelRegistration, OutputDecoder, ProfiledSemanticResult,
    Result, RuntimeInput, SemanticError, SemanticResult, SemanticRuntime, SemanticValue,
};
use semantix_decoders::{Embedder, MeanPoolingEmbeddingDecoder, TensorDecoder};
use semantix_ort::{OrtExecutor, OrtTensorInfo, inspect_model};
use semantix_package::ModelPackage;

/// A loaded Hugging Face + ONNX text model package (`model.toml`, `.onnx`, and `tokenizer.json`).
pub struct TextPackageRuntime {
    runtime: SemanticRuntime,
    model_id: String,
    model_version: String,
    backend: String,
    fixed_batch_size: Option<usize>,
}

impl TextPackageRuntime {
    /// Loads a text model package using the default CPU ONNX Runtime executor.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest, tokenizer, or ONNX contract is invalid.
    pub fn load_cpu(package_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_executor(package_dir, Arc::new(OrtExecutor::new()))
    }

    /// Loads a text model package using a caller-configured model executor.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest, tokenizer, or ONNX contract is invalid.
    pub fn load_with_executor(
        package_dir: impl AsRef<Path>,
        executor: Arc<dyn ModelExecutor>,
    ) -> Result<Self> {
        let backend = executor.backend_name().to_owned();
        let package = ModelPackage::load(package_dir)?;
        let registration = package.registration().clone();
        let model_id = registration.descriptor.id.clone();
        let model_version = registration.descriptor.version.clone();
        let decoder_name = registration.decoder.clone();
        let output = registration
            .descriptor
            .outputs
            .first()
            .ok_or_else(|| {
                SemanticError::InvalidManifest(
                    "model package must declare at least one output".into(),
                )
            })?
            .name
            .clone();
        let sequence_length = fixed_sequence_length(&registration)?;
        let input_contract = inspect_model(&registration.descriptor.source.path)?;
        let (input_ids_type, attention_mask_type, token_type_ids_name) =
            input_tensor_types(&input_contract.inputs)?;
        let fixed_batch_size = fixed_input_batch_size(&input_contract.inputs)?;
        let tokenizer_path = package.resolve_file("tokenizer.json")?;
        let tokenizer = match sequence_length {
            Some(sequence_length) => {
                HfTokenizerAdapter::from_file_with_fixed_length(tokenizer_path, sequence_length)?
            }
            None => HfTokenizerAdapter::from_file(tokenizer_path)?,
        }
        .with_tensor_names("input_ids", "attention_mask", token_type_ids_name)
        .with_tensor_types(input_ids_type, attention_mask_type);
        let decoder: Arc<dyn OutputDecoder> = match decoder_name.as_str() {
            "tensor" => Arc::new(TensorDecoder::new(output)),
            "embedding-mean-pool" => {
                Arc::new(MeanPoolingEmbeddingDecoder::new(output, "attention_mask"))
            }
            unsupported => {
                return Err(SemanticError::InvalidManifest(format!(
                    "unsupported text package decoder `{unsupported}`"
                )));
            }
        };
        let runtime = SemanticRuntime::builder(executor)
            .register_adapter("hf-tokenizer", Arc::new(tokenizer))?
            .register_decoder(decoder_name, decoder)?
            .register_model(registration)?
            .build()?;
        Ok(Self {
            runtime,
            model_id,
            model_version,
            backend,
            fixed_batch_size,
        })
    }

    /// Underlying [`SemanticRuntime`].
    #[must_use]
    pub fn runtime(&self) -> &SemanticRuntime {
        &self.runtime
    }

    /// Consumes the wrapper and returns the underlying [`SemanticRuntime`].
    #[must_use]
    pub fn into_runtime(self) -> SemanticRuntime {
        self.runtime
    }

    /// Registered model identifier from `model.toml`.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Registered model version from `model.toml`.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    /// Executor backend identifier.
    #[must_use]
    pub fn backend(&self) -> &str {
        &self.backend
    }

    /// Fixed ONNX input batch dimension, or `None` when dynamic batching is supported.
    #[must_use]
    pub fn fixed_batch_size(&self) -> Option<usize> {
        self.fixed_batch_size
    }
}

/// Thread-safe (`Send + Sync`) text embedder backed by a local Semantix [`ModelPackage`].
pub struct PackageEmbedder {
    package: TextPackageRuntime,
    batch_size: usize,
}

impl PackageEmbedder {
    /// Loads a CPU embedding package with a default batch size of 32.
    ///
    /// # Errors
    ///
    /// Returns an error if the package cannot be loaded.
    pub fn load(package_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_executor(package_dir, Arc::new(OrtExecutor::new()), 32)
    }

    /// Loads an embedding package with a caller-supplied executor and maximum batch size.
    ///
    /// # Errors
    ///
    /// Returns an error if `batch_size` is zero or the package cannot be loaded.
    pub fn load_with_executor(
        package_dir: impl AsRef<Path>,
        executor: Arc<dyn ModelExecutor>,
        batch_size: usize,
    ) -> Result<Self> {
        Self::from_text_runtime(
            TextPackageRuntime::load_with_executor(package_dir, executor)?,
            batch_size,
        )
    }

    /// Wraps an already-loaded [`TextPackageRuntime`] with batching configuration.
    ///
    /// # Errors
    ///
    /// Returns an error when `batch_size` is zero.
    pub fn from_text_runtime(package: TextPackageRuntime, batch_size: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(SemanticError::InvalidInput(
                "batch size must be at least 1".into(),
            ));
        }
        Ok(Self {
            package,
            batch_size,
        })
    }

    /// Updates the maximum chunk size used for dynamic-batch execution.
    ///
    /// # Errors
    ///
    /// Returns an error when `batch_size` is zero.
    pub fn set_batch_size(&mut self, batch_size: usize) -> Result<()> {
        if batch_size == 0 {
            return Err(SemanticError::InvalidInput(
                "batch size must be at least 1".into(),
            ));
        }
        self.batch_size = batch_size;
        Ok(())
    }

    /// Effective batch size accounting for fixed-batch ONNX models.
    #[must_use]
    pub fn effective_batch_size(&self) -> usize {
        self.package.fixed_batch_size.unwrap_or(self.batch_size)
    }

    /// Registered model identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        self.package.model_id()
    }

    /// Registered model version.
    #[must_use]
    pub fn model_version(&self) -> &str {
        self.package.model_version()
    }

    /// Executor backend identifier.
    #[must_use]
    pub fn backend(&self) -> &str {
        self.package.backend()
    }

    /// Underlying [`SemanticRuntime`].
    #[must_use]
    pub fn runtime(&self) -> &SemanticRuntime {
        self.package.runtime()
    }

    /// Embeds a single text input without requiring mutable access.
    ///
    /// # Errors
    ///
    /// Returns an error if the model fails or is not configured with an embedding decoder.
    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let SemanticResult { value, .. } = self
            .package
            .runtime
            .execute(&self.package.model_id, RuntimeInput::Text(text.into()))?;
        let SemanticValue::Embedding(embedding) = value else {
            return Err(SemanticError::InvalidInput(
                "embedding execution requires the `embedding-mean-pool` decoder".into(),
            ));
        };
        Ok(embedding.values)
    }

    /// Embeds a single text input and returns per-stage execution timings.
    ///
    /// # Errors
    ///
    /// Returns an error if the model fails or is not configured with an embedding decoder.
    pub fn embed_text_profiled(&self, text: &str) -> Result<(Vec<f32>, ExecutionTimings)> {
        let ProfiledSemanticResult {
            result: SemanticResult { value, .. },
            timings,
        } = self
            .package
            .runtime
            .execute_profiled(&self.package.model_id, RuntimeInput::Text(text.into()))?;
        let SemanticValue::Embedding(embedding) = value else {
            return Err(SemanticError::InvalidInput(
                "embedding execution requires the `embedding-mean-pool` decoder".into(),
            ));
        };
        Ok((embedding.values, timings))
    }

    /// Embeds a non-empty slice of texts in chunks of [`Self::effective_batch_size`].
    ///
    /// # Errors
    ///
    /// Returns an error if `texts` is empty or model execution fails.
    pub fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Err(SemanticError::InvalidInput(
                "text batch cannot be empty".into(),
            ));
        }
        let batch_size = self.effective_batch_size();
        let mut embeddings = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(batch_size) {
            let expected = chunk.len();
            let mut batch = chunk.to_vec();
            if let Some(fixed_batch_size) = self.package.fixed_batch_size
                && batch.len() < fixed_batch_size
                && let Some(padding_text) = batch.last().cloned()
            {
                batch.resize(fixed_batch_size, padding_text);
            }
            let model_input_count = batch.len();
            let SemanticResult { value, .. } = self
                .package
                .runtime
                .execute(&self.package.model_id, RuntimeInput::TextBatch(batch))?;
            let values = match value {
                SemanticValue::Embedding(embedding) => vec![embedding.values],
                SemanticValue::Embeddings(batch_embeddings) => batch_embeddings.values,
                _ => {
                    return Err(SemanticError::InvalidInput(
                        "embedding execution requires the `embedding-mean-pool` decoder".into(),
                    ));
                }
            };
            if values.len() != model_input_count {
                return Err(SemanticError::InvalidInput(format!(
                    "batch execution returned {} embeddings for {} model inputs",
                    values.len(),
                    model_input_count
                )));
            }
            embeddings.extend(values.into_iter().take(expected));
        }
        Ok(embeddings)
    }
}

impl Embedder for PackageEmbedder {
    fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        self.embed_text(text)
    }

    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_texts(texts)
    }
}

fn input_tensor_types(
    inputs: &[OrtTensorInfo],
) -> Result<(TokenTensorType, TokenTensorType, Option<String>)> {
    let ids = inputs
        .iter()
        .find(|input| input.name == "input_ids")
        .ok_or_else(|| {
            SemanticError::InvalidManifest("ONNX graph has no `input_ids` input".into())
        })?;
    let mask = inputs
        .iter()
        .find(|input| input.name == "attention_mask")
        .ok_or_else(|| {
            SemanticError::InvalidManifest("ONNX graph has no `attention_mask` input".into())
        })?;
    let input_ids_type = ort_token_type(ids)?;
    let token_type_ids_name = match inputs.iter().find(|input| input.name == "token_type_ids") {
        Some(token_type_ids) if ort_token_type(token_type_ids)? != input_ids_type => {
            return Err(SemanticError::InvalidManifest(
                "`token_type_ids` must have the same numeric type as `input_ids`".into(),
            ));
        }
        Some(token_type_ids) => Some(token_type_ids.name.clone()),
        None => None,
    };
    Ok((input_ids_type, ort_token_type(mask)?, token_type_ids_name))
}

fn fixed_input_batch_size(inputs: &[OrtTensorInfo]) -> Result<Option<usize>> {
    let mut dimensions = Vec::new();
    for name in ["input_ids", "attention_mask", "token_type_ids"] {
        let Some(input) = inputs.iter().find(|input| input.name == name) else {
            continue;
        };
        dimensions.push(input.shape.first().copied().ok_or_else(|| {
            SemanticError::InvalidManifest(format!("ONNX input `{name}` has no batch dimension"))
        })?);
    }
    let Some(first) = dimensions.first().copied() else {
        return Err(SemanticError::InvalidManifest(
            "ONNX graph has no transformer text inputs".into(),
        ));
    };
    if dimensions.iter().any(|dimension| *dimension != first) {
        return Err(SemanticError::InvalidManifest(
            "transformer inputs must declare matching batch dimensions".into(),
        ));
    }
    Ok(first)
}

fn ort_token_type(input: &OrtTensorInfo) -> Result<TokenTensorType> {
    match input.element_type.as_str() {
        "Int64" => Ok(TokenTensorType::I64),
        "Float32" => Ok(TokenTensorType::F32),
        unexpected => Err(SemanticError::InvalidManifest(format!(
            "unsupported tensor type `{unexpected}` for `{}`",
            input.name
        ))),
    }
}

fn fixed_sequence_length(registration: &ModelRegistration) -> Result<Option<usize>> {
    let input = registration
        .descriptor
        .inputs
        .iter()
        .find(|input| input.name == "input_ids")
        .ok_or_else(|| {
            SemanticError::InvalidManifest("model package must declare an `input_ids` input".into())
        })?;
    Ok(input.shape.get(1).and_then(|dimension| *dimension))
}
