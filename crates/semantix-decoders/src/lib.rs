//! Reusable output decoders for Semantix.

use semantix_core::{
    ClassificationResult, DecodeContext, EmbeddingResult, MultiLabelResult, OutputDecoder,
    RankingResult, RegressionResult, Result, SemanticError, SemanticValue, TensorMap,
    TokenLabelResult,
};

fn scores<'a>(outputs: &'a TensorMap, name: &str) -> Result<&'a [f32]> {
    outputs
        .get(name)
        .ok_or_else(|| SemanticError::MissingTensor(name.into()))?
        .f32_slice()
}
fn label(labels: &[String], index: usize) -> String {
    labels
        .get(index)
        .cloned()
        .unwrap_or_else(|| index.to_string())
}
fn probabilities(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials: Vec<_> = values.iter().map(|value| (value - max).exp()).collect();
    let total: f32 = exponentials.iter().sum();
    exponentials
        .into_iter()
        .map(|value| value / total)
        .collect()
}

/// Decodes one vector of class scores into the highest-scoring class.
#[derive(Clone, Debug)]
pub struct ClassificationDecoder {
    output_name: String,
    labels: Vec<String>,
    normalize: bool,
}
impl ClassificationDecoder {
    /// Creates a classification decoder, applying softmax to the scores.
    #[must_use]
    pub fn new(output_name: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            output_name: output_name.into(),
            labels,
            normalize: true,
        }
    }
    /// Sets whether scores are logits that need softmax normalization.
    #[must_use]
    pub fn normalize(mut self, enabled: bool) -> Self {
        self.normalize = enabled;
        self
    }
}
impl OutputDecoder for ClassificationDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        let values = scores(outputs, &self.output_name)?;
        if values.is_empty() {
            return Err(SemanticError::InvalidTensor(
                "classification scores cannot be empty".into(),
            ));
        }
        let scores = if self.normalize {
            probabilities(values)
        } else {
            values.to_vec()
        };
        let (index, score) = scores
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("nonempty scores");
        Ok(SemanticValue::Classification(ClassificationResult {
            label: label(&self.labels, index),
            score,
            index,
        }))
    }
}

/// Decodes independent class scores above a threshold.
#[derive(Clone, Debug)]
pub struct MultiLabelDecoder {
    output_name: String,
    labels: Vec<String>,
    threshold: f32,
    logits: bool,
}
impl MultiLabelDecoder {
    /// Creates a multi-label decoder using sigmoid logits and a 0.5 threshold.
    #[must_use]
    pub fn new(output_name: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            output_name: output_name.into(),
            labels,
            threshold: 0.5,
            logits: true,
        }
    }
    /// Sets the inclusive selection threshold.
    #[must_use]
    pub fn threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }
    /// Sets whether the input values need sigmoid normalization.
    #[must_use]
    pub fn logits(mut self, enabled: bool) -> Self {
        self.logits = enabled;
        self
    }
}
impl OutputDecoder for MultiLabelDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        let labels = scores(outputs, &self.output_name)?
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, value)| {
                let score = if self.logits {
                    1.0 / (1.0 + (-value).exp())
                } else {
                    value
                };
                (score >= self.threshold).then(|| ClassificationResult {
                    label: label(&self.labels, index),
                    score,
                    index,
                })
            })
            .collect();
        Ok(SemanticValue::MultiLabel(MultiLabelResult { labels }))
    }
}

/// Decodes a rank-2 or rank-3 token-by-class score tensor.
#[derive(Clone, Debug)]
pub struct TokenClassificationDecoder {
    output_name: String,
    labels: Vec<String>,
}
impl TokenClassificationDecoder {
    /// Creates a token-classification decoder.
    #[must_use]
    pub fn new(output_name: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            output_name: output_name.into(),
            labels,
        }
    }
}
impl OutputDecoder for TokenClassificationDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        let tensor = outputs
            .get(&self.output_name)
            .ok_or_else(|| SemanticError::MissingTensor(self.output_name.clone()))?;
        let classes = *tensor.shape.last().ok_or_else(|| {
            SemanticError::InvalidTensor("token scores need a class dimension".into())
        })?;
        if classes == 0 || tensor.len() % classes != 0 {
            return Err(SemanticError::InvalidTensor(
                "invalid token score shape".into(),
            ));
        }
        let labels = tensor
            .f32_slice()?
            .chunks_exact(classes)
            .map(|row| {
                let probabilities = probabilities(row);
                let (index, score) = probabilities
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .expect("nonempty classes");
                ClassificationResult {
                    label: label(&self.labels, index),
                    score,
                    index,
                }
            })
            .collect();
        Ok(SemanticValue::TokenLabels(TokenLabelResult { labels }))
    }
}

/// Decodes an `f32` output tensor as an embedding vector.
#[derive(Clone, Debug)]
pub struct EmbeddingDecoder {
    output_name: String,
}
impl EmbeddingDecoder {
    /// Creates an embedding decoder.
    #[must_use]
    pub fn new(output_name: impl Into<String>) -> Self {
        Self {
            output_name: output_name.into(),
        }
    }
}
impl OutputDecoder for EmbeddingDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        Ok(SemanticValue::Embedding(EmbeddingResult {
            values: scores(outputs, &self.output_name)?.to_vec(),
        }))
    }
}

/// Decodes an `f32` output tensor as regression values.
#[derive(Clone, Debug)]
pub struct RegressionDecoder {
    output_name: String,
}
impl RegressionDecoder {
    /// Creates a regression decoder.
    #[must_use]
    pub fn new(output_name: impl Into<String>) -> Self {
        Self {
            output_name: output_name.into(),
        }
    }
}
impl OutputDecoder for RegressionDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        Ok(SemanticValue::Regression(RegressionResult {
            values: scores(outputs, &self.output_name)?.to_vec(),
        }))
    }
}

/// Sorts one score vector into descending ranking order.
#[derive(Clone, Debug)]
pub struct RankingDecoder {
    output_name: String,
    labels: Vec<String>,
}
impl RankingDecoder {
    /// Creates a ranking decoder.
    #[must_use]
    pub fn new(output_name: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            output_name: output_name.into(),
            labels,
        }
    }
}
impl OutputDecoder for RankingDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        let mut items: Vec<_> = scores(outputs, &self.output_name)?
            .iter()
            .copied()
            .enumerate()
            .map(|(index, score)| ClassificationResult {
                label: label(&self.labels, index),
                score,
                index,
            })
            .collect();
        items.sort_by(|left, right| right.score.total_cmp(&left.score));
        Ok(SemanticValue::Ranking(RankingResult { items }))
    }
}

/// Returns one named output tensor without interpretation.
#[derive(Clone, Debug)]
pub struct TensorDecoder {
    output_name: String,
}
impl TensorDecoder {
    /// Creates a tensor-passthrough decoder.
    #[must_use]
    pub fn new(output_name: impl Into<String>) -> Self {
        Self {
            output_name: output_name.into(),
        }
    }
}
impl OutputDecoder for TensorDecoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
        Ok(SemanticValue::Tensor(
            outputs
                .get(&self.output_name)
                .ok_or_else(|| SemanticError::MissingTensor(self.output_name.clone()))?
                .clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use semantix_core::{ModelDescriptor, ModelSource, Tensor, TensorData};
    use std::{collections::BTreeMap, path::PathBuf};
    fn context() -> DecodeContext<'static> {
        let model = Box::leak(Box::new(ModelDescriptor {
            id: "m".into(),
            version: "1".into(),
            source: ModelSource {
                path: PathBuf::new(),
                format: "test".into(),
            },
            inputs: vec![],
            outputs: vec![],
            metadata: BTreeMap::new(),
        }));
        let metadata = Box::leak(Box::new(BTreeMap::new()));
        DecodeContext { model, metadata }
    }
    #[test]
    fn classification_normalizes_logits() {
        let output = [(
            "scores".into(),
            Tensor::new(vec![2], TensorData::F32(vec![0.0, 2.0])).unwrap(),
        )]
        .into();
        let value = ClassificationDecoder::new("scores", vec!["no".into(), "yes".into()])
            .decode(&output, &context())
            .unwrap();
        assert!(
            matches!(value, SemanticValue::Classification(ClassificationResult { ref label, .. }) if label == "yes")
        );
    }
}
