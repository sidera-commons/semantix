use thiserror::Error;

/// Failures raised by Semantix contracts and implementations.
#[derive(Debug, Error)]
pub enum SemanticError {
    /// An input does not match the contract required by a component.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A tensor has an invalid shape or number of elements.
    #[error("invalid tensor: {0}")]
    InvalidTensor(String),
    /// A named tensor is not present.
    #[error("missing tensor `{0}")]
    MissingTensor(String),
    /// A registry entry or model is not present.
    #[error("not found: {0}")]
    NotFound(String),
    /// Two values use the same registry or model identifier.
    #[error("already registered: {0}")]
    AlreadyRegistered(String),
    /// A package or model manifest is invalid.
    #[error("invalid manifest: {0}")]
    InvalidManifest(String),
    /// I/O failed while loading an external asset.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A serialization format could not be read.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    /// A backend reports an execution failure.
    #[error("backend error: {0}")]
    Backend(String),
}

/// A Semantix result.
pub type Result<T> = std::result::Result<T, SemanticError>;
