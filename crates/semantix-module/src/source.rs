use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Application-defined metadata preserved without interpretation.
pub type SemanticMetadata = serde_json::Map<String, serde_json::Value>;

macro_rules! identifier {
    ($name:ident, $docs:literal) => {
        #[doc = $docs]
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub String);
        impl $name {
            /// Creates an opaque identifier. Validation occurs when a module is loaded.
            #[must_use]
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }
            /// Borrows the opaque identifier text.
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fmt(formatter)
            }
        }
        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }
        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.into())
            }
        }
    };
}

identifier!(ModuleId, "An opaque semantic-module identifier.");
identifier!(ModuleVersion, "An opaque semantic-module version.");
identifier!(CollectionId, "An opaque collection identifier.");
identifier!(ItemId, "An opaque semantic item identifier.");
identifier!(ContentHash, "A stable SHA-256 content hash.");

/// The embedding model used by a module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingBinding {
    /// Registered runtime name.
    pub runtime: String,
    /// Required output dimension, when the source constrains it.
    pub expected_dimensions: Option<usize>,
}

/// Generic item-score aggregation methods.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AggregationMethod {
    /// Keep an item's best document score.
    Maximum,
    /// Average its highest `k` document scores.
    MeanTopK {
        /// Number of scores to include.
        k: usize,
    },
    /// Keep the highest score after source-kind weighting.
    WeightedMaximum,
}

/// Ranking limits, aggregation settings, and abstention thresholds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankingConfiguration {
    /// Maximum document matches considered per query.
    pub document_limit: usize,
    /// Maximum ranked items returned per query.
    pub item_limit: usize,
    /// Item-score aggregation method.
    pub aggregation: AggregationMethod,
    /// Abstain if the best score is lower than this value.
    pub minimum_score: Option<f32>,
    /// Abstain if the first-to-second score margin is lower than this value.
    pub minimum_margin: Option<f32>,
    /// Multipliers for `description` and `example` documents.
    pub weights: SourceWeights,
}

/// Source-kind weights used by weighted maximum aggregation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceWeights {
    /// Description-document multiplier.
    pub description: f32,
    /// Positive-example-document multiplier.
    pub example: f32,
}

impl Default for RankingConfiguration {
    fn default() -> Self {
        Self {
            document_limit: 32,
            item_limit: 8,
            aggregation: AggregationMethod::WeightedMaximum,
            minimum_score: None,
            minimum_margin: None,
            weights: SourceWeights {
                description: 1.0,
                example: 1.0,
            },
        }
    }
}

/// Validated module-level configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticModuleManifest {
    /// Module ID.
    pub id: ModuleId,
    /// Module version.
    pub version: ModuleVersion,
    /// Source format version; v1 is currently supported.
    pub format_version: u32,
    /// Named embedding runtime binding.
    pub embedding: EmbeddingBinding,
    /// Ranking behavior.
    pub ranking: RankingConfiguration,
}

/// A collection of opaque semantic items.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticCollection {
    /// Opaque collection ID.
    pub id: CollectionId,
    /// Items belonging to this collection.
    pub items: Vec<SemanticItem>,
}

/// An application-defined opaque item with text sources.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticItem {
    /// Opaque item ID.
    pub id: ItemId,
    /// Canonical positive description (may be empty if examples exist).
    pub description: String,
    /// Positive example texts.
    pub examples: Vec<String>,
    /// Explicit contrast texts, excluded from embedding documents in v1.
    pub contrasts: Vec<String>,
    /// Application metadata which Semantix never interprets.
    pub metadata: SemanticMetadata,
}

/// A module-owned regression/evaluation case.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticEvaluationCase {
    /// Case ID.
    pub id: String,
    /// Target collection.
    pub collection: CollectionId,
    /// Query to rank.
    pub query: String,
    /// Expected item, if this is a positive retrieval case.
    pub expected_item: Option<ItemId>,
    /// Required cutoff for expected items.
    pub within_top_k: Option<usize>,
    /// Items which must not be top-ranked.
    pub forbidden_top_1: Vec<ItemId>,
    /// Whether this case expects an abstention.
    pub expected_abstention: bool,
}

/// Complete source module, including optional source-owned evaluation cases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticModuleSource {
    /// Core manifest information.
    pub manifest: SemanticModuleManifest,
    /// Collections and items.
    pub collections: Vec<SemanticCollection>,
    /// Module regression cases.
    pub evaluations: Vec<SemanticEvaluationCase>,
}

/// Sorts source contents into the canonical order used for hashes and compilation.
#[must_use]
pub fn canonical_source(mut source: SemanticModuleSource) -> SemanticModuleSource {
    source
        .collections
        .sort_by(|left, right| left.id.cmp(&right.id));
    for collection in &mut source.collections {
        collection
            .items
            .sort_by(|left, right| left.id.cmp(&right.id));
    }
    source
        .evaluations
        .sort_by(|left, right| left.id.cmp(&right.id));
    source
}

/// Converts TOML metadata to opaque JSON metadata without inspecting its keys.
pub(crate) fn metadata_from_toml(value: toml::Value) -> crate::Result<SemanticMetadata> {
    let json = serde_json::to_value(value)?;
    match json {
        serde_json::Value::Object(map) => Ok(map),
        _ => Ok(BTreeMap::new().into_iter().collect()),
    }
}
