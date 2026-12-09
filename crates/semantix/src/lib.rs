//! Convenience facade for the Semantix runtime.

pub use semantix_core::*;

#[cfg(feature = "adapters")]
pub use semantix_adapters as adapters;
#[cfg(feature = "decoders")]
pub use semantix_decoders as decoders;
#[cfg(feature = "module")]
pub use semantix_module as module;
#[cfg(feature = "ort")]
pub use semantix_ort as ort;
#[cfg(feature = "package")]
pub use semantix_package as package;

#[cfg(all(
    feature = "ort",
    feature = "hf-tokenizers",
    feature = "package",
    feature = "decoders"
))]
pub mod text_embeddings;
#[cfg(all(
    feature = "ort",
    feature = "hf-tokenizers",
    feature = "package",
    feature = "decoders"
))]
pub use text_embeddings::{PackageEmbedder, TextPackageRuntime};
