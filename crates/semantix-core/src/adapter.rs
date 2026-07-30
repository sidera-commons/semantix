use crate::{ModelDescriptor, Result, RuntimeInput, TensorMap};

/// Converts an application input into tensors expected by a model.
pub trait InputAdapter: Send + Sync {
    /// Converts `input` using the declared model contract.
    ///
    /// # Errors
    ///
    /// Returns an error when the input cannot be represented by this adapter.
    fn adapt(&self, input: &RuntimeInput, model: &ModelDescriptor) -> Result<TensorMap>;
}
