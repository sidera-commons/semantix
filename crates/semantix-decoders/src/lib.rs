//! Reusable output decoders for Semantix.

use semantix_core::{
    ClassificationResult, DecodeContext, EmbeddingBatchResult, EmbeddingResult, MultiLabelResult,
    OutputDecoder, RankingResult, RegressionResult, Result, SemanticError, SemanticValue,
    TensorData, TensorMap, TokenLabelResult,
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

/// Pools token embeddings with an attention mask and optionally L2-normalizes the result.
#[derive(Clone, Debug)]
pub struct MeanPoolingEmbeddingDecoder {
    output_name: String,
    attention_mask_name: String,
    normalize: bool,
}

impl MeanPoolingEmbeddingDecoder {
    /// Creates a mean-pooling embedding decoder with L2 normalization enabled.
    #[must_use]
    pub fn new(output_name: impl Into<String>, attention_mask_name: impl Into<String>) -> Self {
        Self {
            output_name: output_name.into(),
            attention_mask_name: attention_mask_name.into(),
            normalize: true,
        }
    }

    /// Sets whether the pooled embedding is L2-normalized.
    #[must_use]
    pub fn normalize(mut self, enabled: bool) -> Self {
        self.normalize = enabled;
        self
    }
}

impl OutputDecoder for MeanPoolingEmbeddingDecoder {
    fn decode(&self, outputs: &TensorMap, context: &DecodeContext<'_>) -> Result<SemanticValue> {
        let hidden = outputs
            .get(&self.output_name)
            .ok_or_else(|| SemanticError::MissingTensor(self.output_name.clone()))?;
        let [batch, sequence_length, hidden_size] = hidden.shape.as_slice() else {
            return Err(SemanticError::InvalidTensor(
                "mean pooling requires a [batch, sequence, hidden] output tensor".into(),
            ));
        };
        if *batch == 0 || *sequence_length == 0 || *hidden_size == 0 {
            return Err(SemanticError::InvalidTensor(
                "mean pooling requires a non-empty batch, sequence, and hidden dimension".into(),
            ));
        }
        let mask = context
            .inputs
            .get(&self.attention_mask_name)
            .ok_or_else(|| SemanticError::MissingTensor(self.attention_mask_name.clone()))?;
        if mask.shape != vec![*batch, *sequence_length] {
            return Err(SemanticError::InvalidTensor(format!(
                "attention mask shape {:?} does not match output batch and sequence [{batch}, {sequence_length}]",
                mask.shape,
            )));
        }
        let hidden_values = hidden.f32_slice()?;
        let mask_values: Vec<_> = mask_values(mask).collect();
        let mut embeddings = Vec::with_capacity(*batch);
        for batch_index in 0..*batch {
            let mut pooled = vec![0.0; *hidden_size];
            let mut count = 0.0_f32;
            for token_index in 0..*sequence_length {
                if !mask_values[batch_index * sequence_length + token_index] {
                    continue;
                }
                let offset = (batch_index * sequence_length + token_index) * hidden_size;
                for (destination, source) in pooled
                    .iter_mut()
                    .zip(&hidden_values[offset..offset + hidden_size])
                {
                    *destination += source;
                }
                count += 1.0;
            }
            if count == 0.0 {
                return Err(SemanticError::InvalidInput(format!(
                    "attention mask contains no active tokens for batch item {batch_index}"
                )));
            }
            for value in &mut pooled {
                *value /= count;
            }
            if self.normalize {
                l2_normalize(&mut pooled);
            }
            embeddings.push(pooled);
        }
        if embeddings.len() == 1 {
            Ok(SemanticValue::Embedding(EmbeddingResult {
                values: embeddings.pop().expect("one embedding"),
            }))
        } else {
            Ok(SemanticValue::Embeddings(EmbeddingBatchResult {
                values: embeddings,
            }))
        }
    }
}

fn mask_values(mask: &semantix_core::Tensor) -> impl Iterator<Item = bool> + '_ {
    match &mask.data {
        TensorData::F32(values) => {
            Box::new(values.iter().map(|value| *value > 0.0)) as Box<dyn Iterator<Item = bool>>
        }
        TensorData::I64(values) => {
            Box::new(values.iter().map(|value| *value != 0)) as Box<dyn Iterator<Item = bool>>
        }
        TensorData::U8(values) => {
            Box::new(values.iter().map(|value| *value != 0)) as Box<dyn Iterator<Item = bool>>
        }
        TensorData::Bool(values) => {
            Box::new(values.iter().copied()) as Box<dyn Iterator<Item = bool>>
        }
    }
}

/// L2-normalizes a vector in place; an all-zero vector is left unchanged.
pub fn l2_normalize(values: &mut [f32]) {
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in values {
            *value /= norm;
        }
    }
}

/// Computes cosine similarity between equal-length, non-zero vectors.
///
/// # Errors
///
/// Returns an error when dimensions differ or either vector has zero magnitude.
pub fn cosine_similarity(left: &[f32], right: &[f32]) -> Result<f32> {
    if left.len() != right.len() || left.is_empty() {
        return Err(SemanticError::InvalidInput(
            "cosine similarity requires equally sized non-empty vectors".into(),
        ));
    }
    let (dot, left_norm, right_norm) = left.iter().zip(right).fold(
        (0.0, 0.0, 0.0),
        |(dot, left_norm, right_norm), (left, right)| {
            (
                dot + left * right,
                left_norm + left * left,
                right_norm + right * right,
            )
        },
    );
    let denominator = left_norm.sqrt() * right_norm.sqrt();
    if denominator == 0.0 {
        return Err(SemanticError::InvalidInput(
            "cosine similarity is undefined for a zero vector".into(),
        ));
    }
    Ok(dot / denominator)
}

/// Produces embeddings for text that can be compared semantically.
pub trait Embedder {
    /// Embeds one text input into a dense vector.
    ///
    /// # Errors
    ///
    /// Returns an error when the embedding cannot be produced.
    fn embed(&mut self, text: &str) -> Result<Vec<f32>>;

    /// Embeds multiple texts, preserving their input order.
    ///
    /// The default implementation preserves compatibility with embedders that
    /// only support one text at a time. Implementations should override this
    /// to perform one or more batched model executions when available.
    ///
    /// # Errors
    ///
    /// Returns an error when any input cannot be embedded.
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|text| self.embed(text)).collect()
    }
}

/// One candidate ranked against a query.
#[derive(Clone, Debug, PartialEq)]
pub struct RankedCandidate {
    /// The original candidate text.
    pub text: String,
    /// Cosine similarity to the query embedding.
    pub score: f32,
}

/// Embeds a query once, then ranks candidates by descending cosine similarity.
///
/// Equal scores retain their original candidate order.
///
/// # Errors
///
/// Returns an error when no candidates are supplied, embedding fails, cosine
/// similarity is undefined, or a score is non-finite.
pub fn rank_candidates<E: Embedder>(
    embedder: &mut E,
    query: &str,
    candidates: &[String],
) -> Result<Vec<RankedCandidate>> {
    if candidates.is_empty() {
        return Err(SemanticError::InvalidInput(
            "rank requires at least one candidate".into(),
        ));
    }

    let query_embedding = embedder.embed(query)?;
    let candidate_embeddings = embedder.embed_batch(candidates)?;
    if candidate_embeddings.len() != candidates.len() {
        return Err(SemanticError::InvalidInput(format!(
            "embed_batch returned {} embeddings for {} candidates",
            candidate_embeddings.len(),
            candidates.len()
        )));
    }
    let mut ranked = Vec::with_capacity(candidates.len());
    for (text, embedding) in candidates.iter().zip(candidate_embeddings) {
        let score = cosine_similarity(&query_embedding, &embedding)?;
        if !score.is_finite() {
            return Err(SemanticError::InvalidInput(
                "rank produced a non-finite cosine similarity".into(),
            ));
        }
        ranked.push(RankedCandidate {
            text: text.clone(),
            score,
        });
    }
    ranked.sort_by(|left, right| right.score.total_cmp(&left.score));
    Ok(ranked)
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
    use semantix_core::{ModelDescriptor, ModelSource, Tensor, TensorData, TensorMap};
    use std::{
        collections::{BTreeMap, VecDeque},
        path::PathBuf,
    };

    struct FixedEmbedder {
        embeddings: VecDeque<(&'static str, Vec<f32>)>,
        calls: Vec<String>,
    }

    struct BatchedEmbedder {
        query: &'static str,
        query_embedding: Vec<f32>,
        candidate_embeddings: Vec<Vec<f32>>,
        single_calls: usize,
        batch_calls: usize,
    }

    impl Embedder for BatchedEmbedder {
        fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
            assert_eq!(text, self.query);
            self.single_calls += 1;
            Ok(self.query_embedding.clone())
        }

        fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            assert_eq!(texts.len(), self.candidate_embeddings.len());
            self.batch_calls += 1;
            Ok(self.candidate_embeddings.clone())
        }
    }

    impl Embedder for FixedEmbedder {
        fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
            self.calls.push(text.into());
            let (expected, embedding) = self.embeddings.pop_front().expect("test embedding");
            assert_eq!(text, expected);
            Ok(embedding)
        }
    }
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
        let inputs = Box::leak(Box::new(TensorMap::new()));
        DecodeContext {
            model,
            metadata,
            inputs,
        }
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

    #[test]
    fn mean_pooling_ignores_padding_and_normalizes() {
        let outputs = [(
            "hidden".into(),
            Tensor::new(
                vec![1, 3, 2],
                TensorData::F32(vec![3.0, 4.0, 0.0, 0.0, 9.0, 9.0]),
            )
            .unwrap(),
        )]
        .into();
        let inputs = [(
            "mask".into(),
            Tensor::new(vec![1, 3], TensorData::F32(vec![1.0, 1.0, 0.0])).unwrap(),
        )]
        .into();
        let model = ModelDescriptor {
            id: "m".into(),
            version: "1".into(),
            source: ModelSource {
                path: PathBuf::new(),
                format: "test".into(),
            },
            inputs: vec![],
            outputs: vec![],
            metadata: BTreeMap::new(),
        };
        let metadata = BTreeMap::new();
        let context = DecodeContext {
            model: &model,
            metadata: &metadata,
            inputs: &inputs,
        };
        let value = MeanPoolingEmbeddingDecoder::new("hidden", "mask")
            .decode(&outputs, &context)
            .unwrap();
        let SemanticValue::Embedding(EmbeddingResult { values }) = value else {
            panic!("expected embedding");
        };
        assert_eq!(values.len(), 2);
        assert!((values[0] - 0.6).abs() < 1e-6);
        assert!((values[1] - 0.8).abs() < 1e-6);
        assert!(cosine_similarity(&values, &values).unwrap() > 0.9999);
    }

    #[test]
    fn mean_pooling_preserves_batch_order() {
        let outputs = [(
            "hidden".into(),
            Tensor::new(
                vec![2, 3, 2],
                TensorData::F32(vec![
                    3.0, 4.0, 0.0, 0.0, 9.0, 9.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0,
                ]),
            )
            .unwrap(),
        )]
        .into();
        let inputs = [(
            "mask".into(),
            Tensor::new(vec![2, 3], TensorData::I64(vec![1, 1, 0, 1, 0, 1])).unwrap(),
        )]
        .into();
        let model = ModelDescriptor {
            id: "m".into(),
            version: "1".into(),
            source: ModelSource {
                path: PathBuf::new(),
                format: "test".into(),
            },
            inputs: vec![],
            outputs: vec![],
            metadata: BTreeMap::new(),
        };
        let metadata = BTreeMap::new();
        let context = DecodeContext {
            model: &model,
            metadata: &metadata,
            inputs: &inputs,
        };

        let value = MeanPoolingEmbeddingDecoder::new("hidden", "mask")
            .decode(&outputs, &context)
            .unwrap();
        let SemanticValue::Embeddings(EmbeddingBatchResult { values }) = value else {
            panic!("expected embedding batch");
        };
        assert_eq!(values.len(), 2);
        assert!((values[0][0] - 0.6).abs() < 1e-6);
        assert!((values[0][1] - 0.8).abs() < 1e-6);
        let expected = 2.0_f32.sqrt().recip();
        assert!((values[1][0] - expected).abs() < 1e-6);
        assert!((values[1][1] - expected).abs() < 1e-6);
    }

    #[test]
    fn fixed_retrieval_set_ranks_paraphrase_first_and_keeps_ties_stable() {
        let query = "Cheese smells bad.";
        let candidates = vec![
            "Brad is not here.".into(),
            "The cheese has an unpleasant odor.".into(),
            "The server restarted.".into(),
            "Another unrelated sentence.".into(),
        ];
        let mut embedder = FixedEmbedder {
            embeddings: VecDeque::from([
                (query, vec![1.0, 0.0]),
                ("Brad is not here.", vec![0.0, 1.0]),
                ("The cheese has an unpleasant odor.", vec![1.0, 0.0]),
                ("The server restarted.", vec![0.5, 0.5]),
                ("Another unrelated sentence.", vec![0.0, 1.0]),
            ]),
            calls: Vec::new(),
        };

        let ranked = rank_candidates(&mut embedder, query, &candidates).unwrap();

        assert_eq!(
            embedder.calls.iter().filter(|text| *text == query).count(),
            1
        );
        assert_eq!(
            ranked
                .iter()
                .map(|candidate| &candidate.text)
                .collect::<Vec<_>>(),
            vec![
                "The cheese has an unpleasant odor.",
                "The server restarted.",
                "Brad is not here.",
                "Another unrelated sentence.",
            ]
        );
        assert!(ranked[0].score > ranked[1].score);
        assert!((ranked[2].score - ranked[3].score).abs() < f32::EPSILON);
    }

    #[test]
    fn rank_rejects_empty_candidates_and_non_finite_scores() {
        let mut empty_embedder = FixedEmbedder {
            embeddings: VecDeque::new(),
            calls: Vec::new(),
        };
        assert!(matches!(
            rank_candidates(&mut empty_embedder, "query", &[]),
            Err(SemanticError::InvalidInput(message)) if message == "rank requires at least one candidate"
        ));

        let mut non_finite_embedder = FixedEmbedder {
            embeddings: VecDeque::from([("query", vec![f32::NAN]), ("candidate", vec![1.0])]),
            calls: Vec::new(),
        };
        assert!(matches!(
            rank_candidates(&mut non_finite_embedder, "query", &["candidate".into()]),
            Err(SemanticError::InvalidInput(message)) if message == "rank produced a non-finite cosine similarity"
        ));
    }

    #[test]
    fn rank_embeds_the_query_once_and_candidates_as_one_batch() {
        let candidates = vec!["first".into(), "second".into()];
        let mut embedder = BatchedEmbedder {
            query: "query",
            query_embedding: vec![1.0, 0.0],
            candidate_embeddings: vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            single_calls: 0,
            batch_calls: 0,
        };

        let ranked = rank_candidates(&mut embedder, "query", &candidates).unwrap();

        assert_eq!(embedder.single_calls, 1);
        assert_eq!(embedder.batch_calls, 1);
        assert_eq!(ranked[0].text, "second");
    }
}
