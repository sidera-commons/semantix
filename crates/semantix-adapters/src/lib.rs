//! Reusable input adapters for Semantix.

use std::collections::BTreeMap;

use semantix_core::{
    InputAdapter, ModelDescriptor, Result, RuntimeInput, SemanticError, Tensor, TensorData,
    TensorMap,
};

/// Forwards an already-constructed tensor or map of named tensors.
#[derive(Clone, Debug)]
pub struct RawTensorAdapter {
    input_name: String,
}

impl RawTensorAdapter {
    /// Creates an adapter that assigns one unnamed tensor to `input_name`.
    #[must_use]
    pub fn new(input_name: impl Into<String>) -> Self {
        Self {
            input_name: input_name.into(),
        }
    }
}

impl InputAdapter for RawTensorAdapter {
    fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> Result<TensorMap> {
        match input {
            RuntimeInput::Tensor(tensor) => Ok([(self.input_name.clone(), tensor.clone())].into()),
            RuntimeInput::Tensors(tensors) => Ok(tensors.clone()),
            _ => Err(SemanticError::InvalidInput(
                "raw-tensor adapter expects a tensor input".into(),
            )),
        }
    }
}

/// Turns a numeric vector into one `f32` model input tensor.
#[derive(Clone, Debug)]
pub struct NumericVectorAdapter {
    input_name: String,
    add_batch_dimension: bool,
}

impl NumericVectorAdapter {
    /// Creates a numeric-vector adapter.
    #[must_use]
    pub fn new(input_name: impl Into<String>) -> Self {
        Self {
            input_name: input_name.into(),
            add_batch_dimension: true,
        }
    }

    /// Controls whether the generated tensor shape is `[1, length]` or `[length]`.
    #[must_use]
    pub fn with_batch_dimension(mut self, enabled: bool) -> Self {
        self.add_batch_dimension = enabled;
        self
    }
}

impl InputAdapter for NumericVectorAdapter {
    fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> Result<TensorMap> {
        let values = match input {
            RuntimeInput::Numbers(values) => values.clone(),
            _ => {
                return Err(SemanticError::InvalidInput(
                    "numeric-vector adapter expects RuntimeInput::Numbers".into(),
                ));
            }
        };
        let shape = if self.add_batch_dimension {
            vec![1, values.len()]
        } else {
            vec![values.len()]
        };
        Ok([(
            self.input_name.clone(),
            Tensor::new(shape, TensorData::F32(values))?,
        )]
        .into())
    }
}

/// Extracts numeric JSON fields into named `f32` tensors.
#[derive(Clone, Debug, Default)]
pub struct JsonFieldAdapter {
    fields: BTreeMap<String, String>,
}

impl JsonFieldAdapter {
    /// Creates an empty field mapping.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps a JSON object key to a model tensor name.
    #[must_use]
    pub fn map_field(
        mut self,
        input_key: impl Into<String>,
        tensor_name: impl Into<String>,
    ) -> Self {
        self.fields.insert(input_key.into(), tensor_name.into());
        self
    }
}

impl InputAdapter for JsonFieldAdapter {
    fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> Result<TensorMap> {
        let RuntimeInput::Json(serde_json::Value::Object(object)) = input else {
            return Err(SemanticError::InvalidInput(
                "JSON field adapter expects a JSON object".into(),
            ));
        };
        let mut tensors = TensorMap::new();
        for (field, tensor_name) in &self.fields {
            let value = object.get(field).ok_or_else(|| {
                SemanticError::InvalidInput(format!("JSON input has no `{field}` field"))
            })?;
            tensors.insert(tensor_name.clone(), json_tensor(value)?);
        }
        Ok(tensors)
    }
}

fn json_tensor(value: &serde_json::Value) -> Result<Tensor> {
    let mut values = Vec::new();
    let shape = collect_json_numbers(value, &mut values)?;
    Tensor::new(shape, TensorData::F32(values))
}

#[allow(clippy::cast_possible_truncation)] // Semantix's portable float representation is f32.
fn collect_json_numbers(value: &serde_json::Value, values: &mut Vec<f32>) -> Result<Vec<usize>> {
    match value {
        serde_json::Value::Number(number) => {
            values.push(
                number.as_f64().ok_or_else(|| {
                    SemanticError::InvalidInput("JSON number is not finite".into())
                })? as f32,
            );
            Ok(vec![])
        }
        serde_json::Value::Array(items) => {
            let mut child_shape = None;
            for item in items {
                let shape = collect_json_numbers(item, values)?;
                if let Some(expected) = &child_shape {
                    if expected != &shape {
                        return Err(SemanticError::InvalidInput(
                            "JSON numeric arrays must be rectangular".into(),
                        ));
                    }
                } else {
                    child_shape = Some(shape);
                }
            }
            let mut shape = vec![items.len()];
            shape.extend(child_shape.unwrap_or_default());
            Ok(shape)
        }
        _ => Err(SemanticError::InvalidInput(
            "JSON field values must be numbers or numeric arrays".into(),
        )),
    }
}

/// Hugging Face `tokenizers` preprocessing for text transformer models.
///
/// This adapter is available with the `hf-tokenizers` feature and only loads a
/// local `tokenizer.json`; it never downloads tokenizer assets.
#[cfg(feature = "hf-tokenizers")]
#[derive(Clone)]
pub struct HfTokenizerAdapter {
    tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
    input_ids_name: String,
    attention_mask_name: String,
    token_type_ids_name: Option<String>,
    input_ids_type: TokenTensorType,
    attention_mask_type: TokenTensorType,
}

/// Numeric tensor element type used for Hugging Face token IDs and masks.
#[cfg(feature = "hf-tokenizers")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TokenTensorType {
    /// 64-bit integer token IDs, used by most Hugging Face exports.
    #[default]
    I64,
    /// 32-bit floating point token values, used by this ONNX Model Zoo export.
    F32,
}

#[cfg(feature = "hf-tokenizers")]
impl std::fmt::Debug for HfTokenizerAdapter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HfTokenizerAdapter")
            .field("input_ids_name", &self.input_ids_name)
            .field("attention_mask_name", &self.attention_mask_name)
            .field("token_type_ids_name", &self.token_type_ids_name)
            .field("input_ids_type", &self.input_ids_type)
            .field("attention_mask_type", &self.attention_mask_type)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "hf-tokenizers")]
impl HfTokenizerAdapter {
    /// Loads a local Hugging Face `tokenizer.json` file.
    ///
    /// # Errors
    ///
    /// Returns an error when the tokenizer file cannot be parsed.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let mut tokenizer = tokenizers::Tokenizer::from_file(path).map_err(|error| {
            SemanticError::InvalidInput(format!("unable to load tokenizer: {error}"))
        })?;
        tokenizer.with_padding(Some(tokenizers::PaddingParams::default()));
        Ok(Self::from_tokenizer(tokenizer))
    }

    /// Loads a local tokenizer and configures fixed-length truncation and padding.
    ///
    /// # Errors
    ///
    /// Returns an error when the tokenizer cannot be loaded or configured.
    pub fn from_file_with_fixed_length(
        path: impl AsRef<std::path::Path>,
        sequence_length: usize,
    ) -> Result<Self> {
        let mut tokenizer = tokenizers::Tokenizer::from_file(path).map_err(|error| {
            SemanticError::InvalidInput(format!("unable to load tokenizer: {error}"))
        })?;
        tokenizer.with_padding(Some(tokenizers::PaddingParams {
            strategy: tokenizers::PaddingStrategy::Fixed(sequence_length),
            ..tokenizers::PaddingParams::default()
        }));
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: sequence_length,
                ..tokenizers::TruncationParams::default()
            }))
            .map_err(|error| {
                SemanticError::InvalidInput(format!("unable to configure tokenizer: {error}"))
            })?;
        Ok(Self::from_tokenizer(tokenizer))
    }

    fn from_tokenizer(tokenizer: tokenizers::Tokenizer) -> Self {
        Self {
            tokenizer: std::sync::Arc::new(tokenizer),
            input_ids_name: "input_ids".into(),
            attention_mask_name: "attention_mask".into(),
            token_type_ids_name: Some("token_type_ids".into()),
            input_ids_type: TokenTensorType::I64,
            attention_mask_type: TokenTensorType::I64,
        }
    }

    /// Changes the names expected by the model for generated token tensors.
    #[must_use]
    pub fn with_tensor_names(
        mut self,
        input_ids: impl Into<String>,
        attention_mask: impl Into<String>,
        token_type_ids: Option<String>,
    ) -> Self {
        self.input_ids_name = input_ids.into();
        self.attention_mask_name = attention_mask.into();
        self.token_type_ids_name = token_type_ids;
        self
    }

    /// Sets the ONNX numeric type used for token IDs and masks.
    #[must_use]
    pub fn with_tensor_type(mut self, tensor_type: TokenTensorType) -> Self {
        self.input_ids_type = tensor_type;
        self.attention_mask_type = tensor_type;
        self
    }

    /// Sets independent ONNX numeric types for token IDs and attention masks.
    #[must_use]
    pub fn with_tensor_types(
        mut self,
        input_ids_type: TokenTensorType,
        attention_mask_type: TokenTensorType,
    ) -> Self {
        self.input_ids_type = input_ids_type;
        self.attention_mask_type = attention_mask_type;
        self
    }
}

#[cfg(feature = "hf-tokenizers")]
impl InputAdapter for HfTokenizerAdapter {
    fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> Result<TensorMap> {
        match input {
            RuntimeInput::Text(text) => self.adapt_texts(std::slice::from_ref(text)),
            RuntimeInput::TextBatch(texts) => self.adapt_texts(texts),
            _ => Err(SemanticError::InvalidInput(
                "Hugging Face tokenizer adapter expects RuntimeInput::Text or RuntimeInput::TextBatch"
                    .into(),
            )),
        }
    }
}

#[cfg(feature = "hf-tokenizers")]
impl HfTokenizerAdapter {
    fn adapt_texts(&self, texts: &[String]) -> Result<TensorMap> {
        if texts.is_empty() {
            return Err(SemanticError::InvalidInput(
                "text batch cannot be empty".into(),
            ));
        }
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|error| {
                SemanticError::InvalidInput(format!("unable to tokenize input batch: {error}"))
            })?;
        let sequence_length = encodings
            .first()
            .map(tokenizers::Encoding::len)
            .expect("nonempty text batch produces an encoding");
        if sequence_length == 0
            || encodings
                .iter()
                .any(|encoding| encoding.len() != sequence_length)
        {
            return Err(SemanticError::InvalidInput(
                "tokenizer batch must produce equally sized non-empty encodings".into(),
            ));
        }
        let shape = vec![encodings.len(), sequence_length];
        let mut result = TensorMap::new();
        result.insert(
            self.input_ids_name.clone(),
            Tensor::new(
                shape.clone(),
                Self::token_data(
                    self.input_ids_type,
                    encodings
                        .iter()
                        .flat_map(|encoding| encoding.get_ids().iter().copied()),
                ),
            )?,
        );
        result.insert(
            self.attention_mask_name.clone(),
            Tensor::new(
                shape.clone(),
                Self::token_data(
                    self.attention_mask_type,
                    encodings
                        .iter()
                        .flat_map(|encoding| encoding.get_attention_mask().iter().copied()),
                ),
            )?,
        );
        if let Some(name) = &self.token_type_ids_name {
            result.insert(
                name.clone(),
                Tensor::new(
                    shape,
                    Self::token_data(
                        self.input_ids_type,
                        encodings
                            .iter()
                            .flat_map(|encoding| encoding.get_type_ids().iter().copied()),
                    ),
                )?,
            );
        }
        Ok(result)
    }
}

#[cfg(feature = "hf-tokenizers")]
impl HfTokenizerAdapter {
    fn token_data(
        tensor_type: TokenTensorType,
        values: impl IntoIterator<Item = u32>,
    ) -> TensorData {
        match tensor_type {
            TokenTensorType::I64 => TensorData::I64(values.into_iter().map(i64::from).collect()),
            #[allow(clippy::cast_precision_loss)]
            // Vocabulary IDs are exactly representable for supported BERT vocabularies.
            TokenTensorType::F32 => {
                TensorData::F32(values.into_iter().map(|value| value as f32).collect())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use semantix_core::{ModelDescriptor, ModelSource};
    use std::{collections::BTreeMap, path::PathBuf};

    fn descriptor() -> ModelDescriptor {
        ModelDescriptor {
            id: "test".into(),
            version: "1".into(),
            source: ModelSource {
                path: PathBuf::new(),
                format: "test".into(),
            },
            inputs: vec![],
            outputs: vec![],
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn maps_rectangular_json_field() {
        let input = RuntimeInput::Json(serde_json::json!({"features": [[1.0, 2.0], [3.0, 4.0]]}));
        let tensors = JsonFieldAdapter::new()
            .map_field("features", "x")
            .adapt(&input, &descriptor())
            .unwrap();
        assert_eq!(tensors["x"].shape, vec![2, 2]);
    }

    #[cfg(feature = "hf-tokenizers")]
    #[test]
    fn batches_texts_with_dynamic_padding() {
        use ahash::AHashMap;
        use tokenizers::{
            Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit,
        };

        let vocab = AHashMap::from([
            ("<unk>".to_string(), 0),
            ("hello".to_string(), 1),
            ("world".to_string(), 2),
        ]);
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        tokenizer.with_padding(Some(tokenizers::PaddingParams::default()));
        let adapter = HfTokenizerAdapter::from_tokenizer(tokenizer);

        let tensors = adapter
            .adapt(
                &RuntimeInput::TextBatch(vec!["hello".into(), "hello world".into()]),
                &descriptor(),
            )
            .unwrap();

        assert_eq!(tensors["input_ids"].shape, vec![2, 2]);
        assert_eq!(tensors["attention_mask"].shape, vec![2, 2]);
        assert_eq!(
            tensors["attention_mask"].data,
            TensorData::I64(vec![1, 0, 1, 1])
        );
    }
}
