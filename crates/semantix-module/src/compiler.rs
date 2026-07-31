use crate::{
    CompiledCollection, CompiledModuleHeader, CompiledSemanticDocument, CompiledSemanticModule,
    ModuleError, Result, SemanticModuleSource, canonical_source, content_hash, generate_documents,
    validate_source,
};
use semantix_core::{RuntimeInput, SemanticRuntime, SemanticValue};
use std::{collections::BTreeMap, sync::Arc};

/// A named existing Semantix runtime used for embedding text.
#[derive(Clone)]
pub struct RegisteredEmbeddingRuntime {
    /// Runtime name referenced from source manifests.
    pub name: String,
    /// The existing Semantix pipeline.
    pub runtime: Arc<SemanticRuntime>,
    /// Model ID registered in the runtime.
    pub model_id: String,
    /// Stable application-supplied model identity used for compatibility checks.
    pub model_fingerprint: String,
}

/// A registry of named existing Semantix embedding pipelines.
#[derive(Default)]
pub struct RuntimeRegistry {
    runtimes: BTreeMap<String, RegisteredEmbeddingRuntime>,
}
impl RuntimeRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Registers a named runtime; duplicate names are rejected.
    pub fn register(&mut self, runtime: RegisteredEmbeddingRuntime) -> Result<()> {
        if runtime.name.trim().is_empty()
            || runtime.model_id.trim().is_empty()
            || runtime.model_fingerprint.trim().is_empty()
        {
            return Err(ModuleError::Validation(
                "embedding runtime name, model ID, and fingerprint must not be empty".into(),
            ));
        }
        if self
            .runtimes
            .insert(runtime.name.clone(), runtime)
            .is_some()
        {
            return Err(ModuleError::Validation(
                "embedding runtime is already registered".into(),
            ));
        }
        Ok(())
    }
    /// Resolves a runtime by its opaque configured name.
    pub fn get(&self, name: &str) -> Option<&RegisteredEmbeddingRuntime> {
        self.runtimes.get(name)
    }
}

/// Compiles source items by executing registered Semantix embedding runtimes.
pub struct SemanticModuleCompiler<'a> {
    registry: &'a RuntimeRegistry,
    batch_size: usize,
}
impl<'a> SemanticModuleCompiler<'a> {
    /// Creates a compiler using the supplied runtime registry.
    #[must_use]
    pub fn new(registry: &'a RuntimeRegistry) -> Self {
        Self {
            registry,
            batch_size: 32,
        }
    }
    /// Sets the maximum texts passed to the runtime in one invocation.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }
    /// Validates, embeds, and constructs a deterministic compiled module.
    pub fn compile(&self, source: SemanticModuleSource) -> Result<CompiledSemanticModule> {
        if self.batch_size == 0 {
            return Err(ModuleError::Validation(
                "compiler batch size must be at least 1".into(),
            ));
        }
        let source = canonical_source(source);
        validate_source(&source)?;
        let binding = &source.manifest.embedding;
        let runtime = self.registry.get(&binding.runtime).ok_or_else(|| {
            ModuleError::Runtime(format!(
                "named runtime `{}` is not registered",
                binding.runtime
            ))
        })?;
        let documents = generate_documents(&source);
        let mut embeddings = Vec::with_capacity(documents.len());
        for chunk in documents.chunks(self.batch_size) {
            let texts = chunk.iter().map(|document| document.text.clone()).collect();
            embeddings.extend(embed_batch(runtime, texts)?);
        }
        if embeddings.len() != documents.len() {
            return Err(ModuleError::Runtime(
                "embedding runtime returned an incorrect document count".into(),
            ));
        }
        let dimension = embeddings.first().map(Vec::len).ok_or_else(|| {
            ModuleError::Validation("module did not generate semantic documents".into())
        })?;
        if let Some(expected) = binding.expected_dimensions
            && expected != dimension
        {
            return Err(ModuleError::Runtime(format!(
                "embedding dimensions {dimension} do not match expected {expected}"
            )));
        }
        let compiled_documents = documents
            .into_iter()
            .zip(embeddings)
            .map(|(document, embedding)| {
                Ok(CompiledSemanticDocument {
                    identity: document.identity(),
                    source_hash: document.source_hash,
                    embedding: normalize_embedding(embedding)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let source_hash = content_hash(&serde_json::to_vec(&source)?);
        Ok(CompiledSemanticModule {
            header: CompiledModuleHeader {
                format_version: 1,
                module_id: source.manifest.id.clone(),
                module_version: source.manifest.version.clone(),
                source_hash,
                embedding_runtime: binding.runtime.clone(),
                embedding_model_fingerprint: runtime.model_fingerprint.clone(),
                embedding_dimensions: dimension,
                ranking: source.manifest.ranking.clone(),
            },
            collections: source
                .collections
                .iter()
                .map(CompiledCollection::from)
                .collect(),
            documents: compiled_documents,
            evaluations: source.evaluations,
        })
    }
}

pub(crate) fn embed_batch(
    runtime: &RegisteredEmbeddingRuntime,
    texts: Vec<String>,
) -> Result<Vec<Vec<f32>>> {
    let input = if texts.len() == 1 {
        RuntimeInput::Text(texts.into_iter().next().expect("single text"))
    } else {
        RuntimeInput::TextBatch(texts)
    };
    let result = runtime
        .runtime
        .execute(&runtime.model_id, input)
        .map_err(|error| ModuleError::Runtime(error.to_string()))?;
    match result.value {
        SemanticValue::Embedding(value) => Ok(vec![value.values]),
        SemanticValue::Embeddings(value) => Ok(value.values),
        _ => Err(ModuleError::Runtime(
            "configured runtime did not return typed embeddings".into(),
        )),
    }
}
pub(crate) fn normalize_embedding(mut embedding: Vec<f32>) -> Result<Vec<f32>> {
    if embedding.is_empty() || embedding.iter().any(|value| !value.is_finite()) {
        return Err(ModuleError::Runtime(
            "embedding must be non-empty and finite".into(),
        ));
    }
    let length = embedding
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        return Err(ModuleError::Runtime(
            "embedding must have non-zero finite length".into(),
        ));
    }
    for value in &mut embedding {
        *value /= length;
    }
    Ok(embedding)
}
