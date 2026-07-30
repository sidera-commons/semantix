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
}

#[cfg(feature = "hf-tokenizers")]
impl std::fmt::Debug for HfTokenizerAdapter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HfTokenizerAdapter")
            .field("input_ids_name", &self.input_ids_name)
            .field("attention_mask_name", &self.attention_mask_name)
            .field("token_type_ids_name", &self.token_type_ids_name)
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
        let tokenizer = tokenizers::Tokenizer::from_file(path).map_err(|error| {
            SemanticError::InvalidInput(format!("unable to load tokenizer: {error}"))
        })?;
        Ok(Self {
            tokenizer: std::sync::Arc::new(tokenizer),
            input_ids_name: "input_ids".into(),
            attention_mask_name: "attention_mask".into(),
            token_type_ids_name: Some("token_type_ids".into()),
        })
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
}

#[cfg(feature = "hf-tokenizers")]
impl InputAdapter for HfTokenizerAdapter {
    fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> Result<TensorMap> {
        let RuntimeInput::Text(text) = input else {
            return Err(SemanticError::InvalidInput(
                "Hugging Face tokenizer adapter expects RuntimeInput::Text".into(),
            ));
        };
        let encoding = self
            .tokenizer
            .encode(text.as_str(), true)
            .map_err(|error| {
                SemanticError::InvalidInput(format!("unable to tokenize input: {error}"))
            })?;
        let len = encoding.len();
        let mut result = TensorMap::new();
        result.insert(
            self.input_ids_name.clone(),
            Tensor::new(
                vec![1, len],
                TensorData::I64(encoding.get_ids().iter().map(|id| i64::from(*id)).collect()),
            )?,
        );
        result.insert(
            self.attention_mask_name.clone(),
            Tensor::new(
                vec![1, len],
                TensorData::I64(
                    encoding
                        .get_attention_mask()
                        .iter()
                        .map(|mask| i64::from(*mask))
                        .collect(),
                ),
            )?,
        );
        if let Some(name) = &self.token_type_ids_name {
            result.insert(
                name.clone(),
                Tensor::new(
                    vec![1, len],
                    TensorData::I64(
                        encoding
                            .get_type_ids()
                            .iter()
                            .map(|id| i64::from(*id))
                            .collect(),
                    ),
                )?,
            );
        }
        Ok(result)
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
}
