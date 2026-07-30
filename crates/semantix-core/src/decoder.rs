use std::collections::BTreeMap;

use crate::{ModelDescriptor, Result, SemanticValue, TensorMap};

/// Context supplied to an output decoder.
#[derive(Clone, Debug)]
pub struct DecodeContext<'a> {
    /// Descriptor of the executed model.
    pub model: &'a ModelDescriptor,
    /// Stable metadata from the package manifest.
    pub metadata: &'a BTreeMap<String, String>,
    /// Input tensors produced by the adapter for this execution.
    pub inputs: &'a TensorMap,
}

/// Converts raw model output tensors into a typed semantic value.
pub trait OutputDecoder: Send + Sync {
    /// Decodes output tensors with the model's declared context.
    ///
    /// # Errors
    ///
    /// Returns an error when output tensors do not satisfy the decoder contract.
    fn decode(&self, outputs: &TensorMap, context: &DecodeContext<'_>) -> Result<SemanticValue>;
}
