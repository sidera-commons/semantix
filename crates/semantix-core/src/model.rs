use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{Tensor, TensorMap};

/// A model's portable identity and I/O declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    /// Stable model identifier in a runtime.
    pub id: String,
    /// Human-readable model version.
    pub version: String,
    /// Location of the model asset.
    pub source: ModelSource,
    /// Declared input metadata.
    #[serde(default)]
    pub inputs: Vec<ModelInput>,
    /// Declared output metadata.
    #[serde(default)]
    pub outputs: Vec<ModelOutput>,
    /// Application-neutral metadata retained for provenance.
    #[serde(default)]
    pub metadata: std::collections::BTreeMap<String, String>,
}

/// A local model asset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSource {
    /// Path to the executable model asset.
    pub path: PathBuf,
    /// Portable format identifier such as `onnx`.
    pub format: String,
}

/// Declared model input metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInput {
    /// Input tensor name.
    pub name: String,
    /// Optional declared dimensions; `None` represents a dynamic dimension.
    #[serde(default)]
    pub shape: Vec<Option<usize>>,
}

/// Declared model output metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOutput {
    /// Output tensor name.
    pub name: String,
    /// Optional declared dimensions; `None` represents a dynamic dimension.
    #[serde(default)]
    pub shape: Vec<Option<usize>>,
}

/// An application input before preprocessing.
#[derive(Clone, Debug, PartialEq)]
pub enum RuntimeInput {
    /// UTF-8 text.
    Text(String),
    /// Ordered UTF-8 texts for one batched model execution.
    TextBatch(Vec<String>),
    /// A numeric vector.
    Numbers(Vec<f32>),
    /// Structured JSON data.
    Json(serde_json::Value),
    /// One unnamed tensor.
    Tensor(Tensor),
    /// Tensors already named for the model.
    Tensors(TensorMap),
}
