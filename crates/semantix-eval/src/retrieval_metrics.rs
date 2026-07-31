use serde::{Deserialize, Serialize};
/// Aggregate retrieval and abstention metrics for a module evaluation run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetrievalMetrics {
    pub case_count: usize,
    pub accuracy_at_1: f32,
    pub recall_at_k: f32,
    pub mean_reciprocal_rank: f32,
    pub mean_expected_item_score: Option<f32>,
    pub mean_first_to_second_margin: Option<f32>,
    pub forbidden_top_1_count: usize,
    pub abstention_precision: Option<f32>,
    pub abstention_recall: Option<f32>,
    pub mean_embedding_latency_ms: f64,
    pub mean_ranking_latency_ms: f64,
}
