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
        let object = match input {
            RuntimeInput::Json(serde_json::Value::Object(object)) => object,
            _ => {
                return Err(SemanticError::InvalidInput(
                    "JSON field adapter expects a JSON object".into(),
                ));
            }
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
