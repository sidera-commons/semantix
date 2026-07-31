use crate::{CollectionId, ModuleId, ModuleVersion};
use serde::{Deserialize, Serialize};
use std::time::Duration;
/// Threshold values applied while ranking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankingThresholdTrace {
    pub minimum_score: Option<f32>,
    pub minimum_margin: Option<f32>,
    pub best_score: Option<f32>,
    pub first_to_second_margin: Option<f32>,
}
/// Time spent embedding and ranking one query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticRankTimings {
    #[serde(with = "duration_millis")]
    pub embedding: Duration,
    #[serde(with = "duration_millis")]
    pub ranking: Duration,
}
/// Non-sensitive execution trace; raw query text is never retained.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticRankTrace {
    pub module_id: ModuleId,
    pub module_version: ModuleVersion,
    pub collection_id: CollectionId,
    pub embedding_runtime: String,
    pub embedding_model_fingerprint: String,
    pub document_count: usize,
    pub compared_document_count: usize,
    pub candidate_item_count: usize,
    pub thresholds: RankingThresholdTrace,
    pub timings: SemanticRankTimings,
}
mod duration_millis {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;
    pub fn serialize<S: Serializer>(value: &Duration, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u128(value.as_millis())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
        Ok(Duration::from_millis(
            u64::try_from(u128::deserialize(deserializer)?).map_err(serde::de::Error::custom)?,
        ))
    }
}
