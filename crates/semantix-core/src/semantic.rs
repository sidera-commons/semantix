use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::Tensor;

/// A normalized, application-neutral model result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum SemanticValue {
    /// One best label and its confidence.
    Classification(ClassificationResult),
    /// Labels independently selected above a threshold.
    MultiLabel(MultiLabelResult),
    /// Labels assigned to an ordered token sequence.
    TokenLabels(TokenLabelResult),
    /// A dense vector representation.
    Embedding(EmbeddingResult),
    /// Dense vector representations in input order.
    Embeddings(EmbeddingBatchResult),
    /// Ordered scored items.
    Ranking(RankingResult),
    /// One or more numeric values.
    Regression(RegressionResult),
    /// Application-neutral structured data.
    Record(StructuredRecord),
    /// A backend-neutral tensor.
    Tensor(Tensor),
}

/// Single-label classification output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassificationResult {
    /// Human-readable label selected by the decoder.
    pub label: String,
    /// Model score associated with the label.
    pub score: f32,
    /// Zero-based label index in the decoder's label map.
    pub index: usize,
}
/// Independent labels output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiLabelResult {
    /// Labels that satisfied the configured threshold.
    pub labels: Vec<ClassificationResult>,
}
/// One label per token.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenLabelResult {
    /// Labels in token order.
    pub labels: Vec<ClassificationResult>,
}
/// Dense vector output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingResult {
    /// Vector components in model output order.
    pub values: Vec<f32>,
}
/// Dense vector representations in input order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingBatchResult {
    /// One vector for each input text.
    pub values: Vec<Vec<f32>>,
}
/// Ordered ranking output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankingResult {
    /// Items ordered from highest to lowest score.
    pub items: Vec<ClassificationResult>,
}
/// Regression output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegressionResult {
    /// Predicted numeric values in model output order.
    pub values: Vec<f32>,
}
/// Structured output reserved for reusable record-oriented decoders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StructuredRecord {
    /// Named JSON-compatible output fields.
    pub fields: BTreeMap<String, serde_json::Value>,
}
