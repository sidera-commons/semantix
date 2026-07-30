//! ONNX Runtime executor for Semantix.

use std::sync::Mutex;

use ort::value::{DynTensor, DynValue, Shape, Tensor as OrtTensor};
use semantix_core::{
    LoadedModel, ModelDescriptor, ModelExecutor, Result, SemanticError, Tensor, TensorData,
    TensorMap,
};

/// A CPU ONNX Runtime executor.
#[derive(Clone, Debug, Default)]
pub struct OrtExecutor;

impl OrtExecutor {
    /// Creates a CPU ONNX Runtime executor.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl ModelExecutor for OrtExecutor {
    fn backend_name(&self) -> &str {
        static BACKEND: &str = "onnx-runtime";
        BACKEND
    }

    fn load(&self, descriptor: &ModelDescriptor) -> Result<Box<dyn LoadedModel>> {
        if descriptor.source.format != "onnx" {
            return Err(SemanticError::Backend(format!(
                "ORT only supports `onnx` sources, not `{}`",
                descriptor.source.format
            )));
        }
        let session = ort::session::Session::builder()
            .map_err(|error| ort_error(&error))?
            .commit_from_file(&descriptor.source.path)
            .map_err(|error| ort_error(&error))?;
        Ok(Box::new(OrtModel {
            session: Mutex::new(session),
        }))
    }
}

/// An ONNX Runtime executor that requests the CUDA execution provider.
///
/// This type is available with the `cuda` feature. Loading still fails clearly
/// when the host lacks the matching CUDA-enabled ONNX Runtime dependencies.
#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
pub struct CudaOrtExecutor {
    device_id: i32,
}

#[cfg(feature = "cuda")]
impl CudaOrtExecutor {
    /// Creates a CUDA executor for one CUDA device.
    #[must_use]
    pub fn new(device_id: i32) -> Self {
        Self { device_id }
    }
}

#[cfg(feature = "cuda")]
impl ModelExecutor for CudaOrtExecutor {
    fn backend_name(&self) -> &str {
        static BACKEND: &str = "onnx-runtime-cuda";
        BACKEND
    }

    fn load(&self, descriptor: &ModelDescriptor) -> Result<Box<dyn LoadedModel>> {
        if descriptor.source.format != "onnx" {
            return Err(SemanticError::Backend(format!(
                "ORT only supports `onnx` sources, not `{}`",
                descriptor.source.format
            )));
        }
        let provider = ort::ep::CUDA::default()
            .with_device_id(self.device_id)
            .build();
        let session = ort::session::Session::builder()
            .map_err(|error| ort_error(&error))?
            .with_execution_providers([provider])
            .map_err(|error| SemanticError::Backend(error.to_string()))?
            .commit_from_file(&descriptor.source.path)
            .map_err(|error| ort_error(&error))?;
        Ok(Box::new(OrtModel {
            session: Mutex::new(session),
        }))
    }
}

struct OrtModel {
    session: Mutex<ort::session::Session>,
}

impl LoadedModel for OrtModel {
    fn execute(&self, inputs: &TensorMap) -> Result<TensorMap> {
        let values = inputs
            .iter()
            .map(|(name, tensor)| Ok((name.clone(), to_ort_tensor(tensor)?)))
            .collect::<Result<Vec<_>>>()?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| SemanticError::Backend("ORT session lock was poisoned".into()))?;
        let outputs = session.run(values).map_err(|error| ort_error(&error))?;
        outputs
            .into_iter()
            .map(|(name, value)| Ok((name.to_owned(), from_ort_tensor(&value)?)))
            .collect()
    }
}

#[allow(clippy::redundant_closure_for_method_calls)] // Rust cannot infer the desired tensor `upcast` overload.
fn to_ort_tensor(tensor: &Tensor) -> Result<DynTensor> {
    let tensor = match &tensor.data {
        TensorData::F32(values) => {
            OrtTensor::<f32>::from_array((tensor.shape.clone(), values.clone()))
                .map(|value| value.upcast())
        }
        TensorData::I64(values) => {
            OrtTensor::<i64>::from_array((tensor.shape.clone(), values.clone()))
                .map(|value| value.upcast())
        }
        TensorData::U8(values) => {
            OrtTensor::<u8>::from_array((tensor.shape.clone(), values.clone()))
                .map(|value| value.upcast())
        }
        TensorData::Bool(_) => {
            return Err(SemanticError::Backend(
                "ORT boolean inputs are not supported by this v0 adapter".into(),
            ));
        }
    };
    tensor.map_err(|error| ort_error(&error))
}

fn from_ort_tensor(tensor: &DynValue) -> Result<Tensor> {
    if let Ok((shape, values)) = tensor.try_extract_tensor::<f32>() {
        return Tensor::new(checked_shape(shape)?, TensorData::F32(values.to_vec()));
    }
    if let Ok((shape, values)) = tensor.try_extract_tensor::<i64>() {
        return Tensor::new(checked_shape(shape)?, TensorData::I64(values.to_vec()));
    }
    if let Ok((shape, values)) = tensor.try_extract_tensor::<u8>() {
        return Tensor::new(checked_shape(shape)?, TensorData::U8(values.to_vec()));
    }
    Err(SemanticError::Backend(
        "ORT output type is not supported by Semantix v0".into(),
    ))
}

fn checked_shape(shape: &Shape) -> Result<Vec<usize>> {
    shape
        .iter()
        .map(|dimension| {
            usize::try_from(*dimension).map_err(|_| {
                SemanticError::Backend("ORT returned a negative tensor dimension".into())
            })
        })
        .collect()
}

fn ort_error(error: &ort::Error) -> SemanticError {
    SemanticError::Backend(error.to_string())
}
