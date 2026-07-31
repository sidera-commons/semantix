use std::io;

/// Errors returned by semantic-module loading, compilation, and ranking.
#[derive(Debug, thiserror::Error)]
pub enum ModuleError {
    /// The module source or compiled artifact is malformed.
    #[error("invalid semantic module: {0}")]
    Validation(String),
    /// An I/O operation failed.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// TOML parsing failed.
    #[error("invalid TOML: {0}")]
    Toml(#[from] toml::de::Error),
    /// JSON serialization or parsing failed.
    #[error("invalid module serialization: {0}")]
    Json(#[from] serde_json::Error),
    /// A configured embedding runtime was unavailable or incompatible.
    #[error("embedding runtime error: {0}")]
    Runtime(String),
    /// A compiled artifact was corrupt or unsupported.
    #[error("corrupt compiled module: {0}")]
    CorruptArtifact(String),
}

/// Convenient result alias for this crate.
pub type Result<T> = std::result::Result<T, ModuleError>;
