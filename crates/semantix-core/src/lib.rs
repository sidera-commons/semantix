//! Backend-neutral contracts and runtime orchestration for Semantix.

mod adapter;
mod decoder;
mod error;
mod executor;
mod model;
mod runtime;
mod semantic;
mod tensor;

pub use adapter::InputAdapter;
pub use decoder::{DecodeContext, OutputDecoder};
pub use error::{Result, SemanticError};
pub use executor::{LoadedModel, ModelExecutor};
pub use model::{ModelDescriptor, ModelInput, ModelOutput, ModelSource, RuntimeInput};
pub use runtime::{ModelRegistration, SemanticResult, SemanticRuntime, SemanticRuntimeBuilder};
pub use semantic::{
    ClassificationResult, EmbeddingResult, MultiLabelResult, RankingResult, RegressionResult,
    SemanticValue, StructuredRecord, TokenLabelResult,
};
pub use tensor::{Tensor, TensorData, TensorMap};
