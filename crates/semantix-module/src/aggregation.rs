use crate::{AggregationMethod, ModuleError, Result, SemanticSourceKind, SourceWeights};
/// Scores a set of document matches for one item.
pub fn aggregate(
    method: &AggregationMethod,
    weights: &SourceWeights,
    matches: &[(SemanticSourceKind, f32)],
) -> Result<f32> {
    if matches.is_empty() {
        return Err(ModuleError::Validation(
            "cannot aggregate an item with no documents".into(),
        ));
    }
    if matches.iter().any(|(_, score)| !score.is_finite()) {
        return Err(ModuleError::Runtime(
            "document similarity must be finite".into(),
        ));
    }
    match method {
        AggregationMethod::Maximum => Ok(matches
            .iter()
            .map(|(_, score)| *score)
            .fold(f32::NEG_INFINITY, f32::max)),
        AggregationMethod::MeanTopK { k } => {
            if *k == 0 {
                return Err(ModuleError::Validation("mean-top-k requires k >= 1".into()));
            }
            let mut scores: Vec<_> = matches.iter().map(|(_, score)| *score).collect();
            scores.sort_by(f32::total_cmp);
            Ok(scores.iter().rev().take(*k).sum::<f32>() / scores.len().min(*k) as f32)
        }
        AggregationMethod::WeightedMaximum => Ok(matches
            .iter()
            .map(|(kind, score)| {
                *score
                    * match kind {
                        SemanticSourceKind::Description => weights.description,
                        SemanticSourceKind::PositiveExample => weights.example,
                    }
            })
            .fold(f32::NEG_INFINITY, f32::max)),
    }
}
/// Applies source-kind weighting to one document score.
#[must_use]
pub fn weighted_score(kind: SemanticSourceKind, similarity: f32, weights: &SourceWeights) -> f32 {
    similarity
        * match kind {
            SemanticSourceKind::Description => weights.description,
            SemanticSourceKind::PositiveExample => weights.example,
        }
}
