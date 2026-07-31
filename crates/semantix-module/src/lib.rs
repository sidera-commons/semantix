//! Generic, domain-neutral semantic module compilation and retrieval.
#![allow(missing_docs)] // Public data mirrors a declarative artifact format.
#![allow(
    clippy::cast_precision_loss,
    clippy::default_trait_access,
    clippy::double_must_use,
    clippy::items_after_statements,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::unnecessary_semicolon,
    clippy::wildcard_imports
)]
mod aggregation;
mod compiled;
mod compiler;
mod document;
mod error;
mod evidence;
mod export;
mod loader;
mod manifest;
mod ranking;
mod source;
mod trace;
mod validation;

pub use aggregation::{aggregate, weighted_score};
pub use compiled::{
    CompiledCollection, CompiledModuleHeader, CompiledSemanticDocument, CompiledSemanticItem,
    CompiledSemanticModule,
};
pub use compiler::{RegisteredEmbeddingRuntime, RuntimeRegistry, SemanticModuleCompiler};
pub use document::{
    SemanticDocument, SemanticDocumentIdentity, SemanticSourceKind, content_hash,
    generate_documents,
};
pub use error::{ModuleError, Result};
pub use evidence::SemanticMatchEvidence;
pub use export::{TrainingPair, TrainingTriplet, export_pairs, export_triplets};
pub use loader::{LoadedSemanticModule, artifact_hash, read_compiled, write_compiled};
pub use manifest::load_source;
pub use ranking::{
    RankedSemanticItem, SemanticRankCompletion, SemanticRankRequest, SemanticRankResult,
};
pub use source::{
    AggregationMethod, CollectionId, ContentHash, EmbeddingBinding, ItemId, ModuleId,
    ModuleVersion, RankingConfiguration, SemanticCollection, SemanticEvaluationCase, SemanticItem,
    SemanticMetadata, SemanticModuleManifest, SemanticModuleSource, SourceWeights,
    canonical_source,
};
pub use trace::{RankingThresholdTrace, SemanticRankTimings, SemanticRankTrace};
pub use validation::validate_source;
