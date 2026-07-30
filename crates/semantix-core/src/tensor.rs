use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{Result, SemanticError};

/// A tensor represented in a backend-neutral, owned form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tensor {
    /// Dimensions in row-major order.
    pub shape: Vec<usize>,
    /// Values in row-major order.
    pub data: TensorData,
}

impl Tensor {
    /// Constructs a validated tensor.
    ///
    /// # Errors
    ///
    /// Returns an error when the shape does not match the element count or overflows.
    pub fn new(shape: Vec<usize>, data: TensorData) -> Result<Self> {
        let expected = shape
            .iter()
            .try_fold(1_usize, |size, dim| size.checked_mul(*dim))
            .ok_or_else(|| {
                SemanticError::InvalidTensor("shape element count overflows usize".into())
            })?;
        if expected != data.len() {
            return Err(SemanticError::InvalidTensor(format!(
                "shape {shape:?} requires {expected} elements, but data has {}",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Returns the number of stored elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns whether the tensor has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the tensor values as `f32`, if they are floating-point values.
    ///
    /// # Errors
    ///
    /// Returns an error when this tensor uses another element type.
    pub fn f32_slice(&self) -> Result<&[f32]> {
        match &self.data {
            TensorData::F32(values) => Ok(values),
            _ => Err(SemanticError::InvalidTensor(
                "expected an f32 tensor".into(),
            )),
        }
    }
}

/// Supported, serializable tensor element data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "values", rename_all = "snake_case")]
pub enum TensorData {
    /// 32-bit floating-point values.
    F32(Vec<f32>),
    /// 64-bit signed integer values.
    I64(Vec<i64>),
    /// Unsigned byte values.
    U8(Vec<u8>),
    /// Boolean values.
    Bool(Vec<bool>),
}

impl TensorData {
    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    /// Whether there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A deterministic collection of tensors indexed by model I/O name.
pub type TensorMap = BTreeMap<String, Tensor>;
