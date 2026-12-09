//! ONNX Runtime executor for Semantix.

use std::{path::Path, sync::Mutex};

use ort::value::{DynTensor, DynValue, Shape, Tensor as OrtTensor};
use semantix_core::{
    LoadedModel, ModelDescriptor, ModelExecutor, Result, SemanticError, Tensor, TensorData,
    TensorMap,
};
use serde::Serialize;

/// Backend-neutral input/output metadata discovered from an ONNX model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrtModelIo {
    /// Model input names and declared shapes.
    pub inputs: Vec<OrtTensorInfo>,
    /// Model output names and declared shapes.
    pub outputs: Vec<OrtTensorInfo>,
}

/// A tensor input or output declared by an ONNX graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct OrtTensorInfo {
    /// ONNX graph I/O name.
    pub name: String,
    /// Declared dimensions; `None` is a dynamic dimension.
    pub shape: Vec<Option<usize>>,
    /// ONNX element type as reported by `ort`, such as `Float32` or `Int64`.
    pub element_type: String,
}

/// Loads an ONNX graph and reports its declared input/output contract.
///
/// # Errors
///
/// Returns an error when ONNX Runtime cannot load the graph or an I/O is not a tensor.
pub fn inspect_model(path: impl AsRef<Path>) -> Result<OrtModelIo> {
    let session = ort::session::Session::builder()
        .map_err(|error| ort_error(&error))?
        .commit_from_file(path)
        .map_err(|error| ort_error(&error))?;
    Ok(OrtModelIo {
        inputs: session
            .inputs()
            .iter()
            .map(model_input)
            .collect::<Result<_>>()?,
        outputs: session
            .outputs()
            .iter()
            .map(model_output)
            .collect::<Result<_>>()?,
    })
}

/// A CPU ONNX Runtime executor.
#[derive(Clone, Debug, Default)]
pub struct OrtExecutor {
    intra_threads: Option<usize>,
}

impl OrtExecutor {
    /// Creates a CPU ONNX Runtime executor.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Caps the intra-op threads configured on loaded ONNX Runtime sessions.
    #[must_use]
    pub fn with_intra_threads(mut self, threads: usize) -> Self {
        self.intra_threads = Some(threads);
        self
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
        let session = configure_intra_threads(
            ort::session::Session::builder().map_err(|error| ort_error(&error))?,
            self.intra_threads,
        )?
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
    intra_threads: Option<usize>,
}

#[cfg(feature = "cuda")]
impl CudaOrtExecutor {
    /// Creates a CUDA executor for one CUDA device.
    #[must_use]
    pub fn new(device_id: i32) -> Self {
        Self {
            device_id,
            intra_threads: None,
        }
    }

    /// Caps the intra-op threads configured on loaded ONNX Runtime sessions.
    #[must_use]
    pub fn with_intra_threads(mut self, threads: usize) -> Self {
        self.intra_threads = Some(threads);
        self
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
        let builder = configure_intra_threads(
            ort::session::Session::builder().map_err(|error| ort_error(&error))?,
            self.intra_threads,
        )?;
        let session = builder
            .with_execution_providers([provider])
            .map_err(|error| SemanticError::Backend(error.to_string()))?
            .commit_from_file(&descriptor.source.path)
            .map_err(|error| ort_error(&error))?;
        Ok(Box::new(OrtModel {
            session: Mutex::new(session),
        }))
    }
}

fn configure_intra_threads(
    builder: ort::session::builder::SessionBuilder,
    intra_threads: Option<usize>,
) -> Result<ort::session::builder::SessionBuilder> {
    let Some(threads) = intra_threads else {
        return Ok(builder);
    };
    if threads == 0 {
        return Err(SemanticError::InvalidInput(
            "ORT intra_threads must be at least 1".into(),
        ));
    }
    builder
        .with_intra_threads(threads)
        .map_err(|error| SemanticError::Backend(error.to_string()))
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

fn tensor_info(outlet: &ort::value::Outlet) -> Result<OrtTensorInfo> {
    let ort::value::ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
        return Err(SemanticError::Backend(format!(
            "ONNX I/O `{}` is not a tensor",
            outlet.name()
        )));
    };
    let shape = shape
        .iter()
        .map(|dimension| {
            if *dimension < 0 {
                Ok(None)
            } else {
                usize::try_from(*dimension).map(Some).map_err(|_| {
                    SemanticError::Backend("ONNX tensor dimension exceeds usize".into())
                })
            }
        })
        .collect::<Result<_>>()?;
    Ok(OrtTensorInfo {
        name: outlet.name().to_owned(),
        shape,
        element_type: format!("{ty:?}"),
    })
}

fn model_input(outlet: &ort::value::Outlet) -> Result<OrtTensorInfo> {
    tensor_info(outlet)
}
fn model_output(outlet: &ort::value::Outlet) -> Result<OrtTensorInfo> {
    tensor_info(outlet)
}

fn ort_error(error: &ort::Error) -> SemanticError {
    SemanticError::Backend(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::PathBuf};

    use semantix_core::{ModelDescriptor, ModelExecutor, ModelSource, SemanticError};

    use super::OrtExecutor;

    #[test]
    fn rejects_zero_intra_threads() {
        let descriptor = ModelDescriptor {
            id: "test".into(),
            version: "1".into(),
            source: ModelSource {
                path: PathBuf::from("unused.onnx"),
                format: "onnx".into(),
            },
            inputs: vec![],
            outputs: vec![],
            metadata: BTreeMap::new(),
        };
        assert!(matches!(
            OrtExecutor::new().with_intra_threads(0).load(&descriptor),
            Err(SemanticError::InvalidInput(message))
                if message == "ORT intra_threads must be at least 1"
        ));
    }
}
