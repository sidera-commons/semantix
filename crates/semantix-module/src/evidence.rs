use crate::{ContentHash, SemanticSourceKind};
use serde::{Deserialize, Serialize};
/// One document match that contributed to an item score.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticMatchEvidence {
    pub source_kind: SemanticSourceKind,
    pub source_index: Option<usize>,
    pub source_hash: ContentHash,
    pub similarity: f32,
    pub weighted_score: f32,
}
