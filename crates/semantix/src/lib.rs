//! Convenience facade for the Semantix runtime.

pub use semantix_core::*;

#[cfg(feature = "adapters")]
pub use semantix_adapters as adapters;
#[cfg(feature = "decoders")]
pub use semantix_decoders as decoders;
#[cfg(feature = "ort")]
pub use semantix_ort as ort;
#[cfg(feature = "package")]
pub use semantix_package as package;
