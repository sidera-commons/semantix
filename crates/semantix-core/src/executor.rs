use crate::{ModelDescriptor, Result, TensorMap};

/// Loads executable models for one inference backend.
pub trait ModelExecutor: Send + Sync {
    /// A stable backend identifier, included in execution provenance.
    fn backend_name(&self) -> &str;
    /// Loads the model described by the portable descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend cannot load the model.
    fn load(&self, descriptor: &ModelDescriptor) -> Result<Box<dyn LoadedModel>>;
}

/// A model loaded by a [`ModelExecutor`].
pub trait LoadedModel: Send + Sync {
    /// Executes the model against named tensors.
    ///
    /// # Errors
    ///
    /// Returns an error when the inputs are invalid or model execution fails.
    fn execute(&self, inputs: &TensorMap) -> Result<TensorMap>;
}
