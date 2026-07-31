use crate::{ModuleEvaluationFailure, ModuleEvaluationReport, RetrievalMetrics};
use semantix_module::{
    LoadedSemanticModule, RuntimeRegistry, SemanticRankCompletion, SemanticRankRequest,
};
/// Evaluates every source-owned retrieval case using a compiled module and compatible runtime.
#[must_use]
pub fn evaluate_module(
    module: &LoadedSemanticModule,
    registry: &RuntimeRegistry,
) -> ModuleEvaluationReport {
    let cases = module.evaluations();
    let mut failures = Vec::new();
    let mut top1 = 0usize;
    let mut recall = 0usize;
    let mut reciprocal = 0.0f32;
    let mut expected_scores = Vec::new();
    let mut margins = Vec::new();
    let mut forbidden = 0usize;
    let mut expected_abstentions = 0usize;
    let mut actual_abstentions = 0usize;
    let mut correct_abstentions = 0usize;
    let mut embed_ms = 0.0;
    let mut rank_ms = 0.0;
    for case in cases {
        let result = match module.rank(
            registry,
            SemanticRankRequest {
                collection: &case.collection,
                query: &case.query,
                limit: case.within_top_k,
            },
        ) {
            Ok(result) => result,
            Err(error) => {
                failures.push(ModuleEvaluationFailure {
                    case_id: case.id.clone(),
                    message: error.to_string(),
                    actual_top_1: None,
                });
                continue;
            }
        };
        embed_ms += result.trace.timings.embedding.as_secs_f64() * 1000.0;
        rank_ms += result.trace.timings.ranking.as_secs_f64() * 1000.0;
        let is_abstention = result.completion != SemanticRankCompletion::Ranked;
        if is_abstention {
            actual_abstentions += 1;
        }
        if case.expected_abstention {
            expected_abstentions += 1;
            if is_abstention {
                correct_abstentions += 1;
            } else {
                failures.push(ModuleEvaluationFailure {
                    case_id: case.id.clone(),
                    message: "expected abstention".into(),
                    actual_top_1: result.items.first().map(|item| item.item_id.clone()),
                });
            }
            continue;
        }
        if is_abstention {
            failures.push(ModuleEvaluationFailure {
                case_id: case.id.clone(),
                message: "unexpected abstention".into(),
                actual_top_1: result.items.first().map(|item| item.item_id.clone()),
            });
            continue;
        }
        let actual = result.items.first().map(|item| item.item_id.clone());
        if case
            .forbidden_top_1
            .iter()
            .any(|item| Some(item) == actual.as_ref())
        {
            forbidden += 1;
            failures.push(ModuleEvaluationFailure {
                case_id: case.id.clone(),
                message: "forbidden item ranked first".into(),
                actual_top_1: actual.clone(),
            });
        }
        if let Some(expected) = &case.expected_item {
            let position = result
                .items
                .iter()
                .position(|item| &item.item_id == expected);
            if actual.as_ref() == Some(expected) {
                top1 += 1;
            }
            if let Some(position) = position {
                reciprocal += 1.0 / (position + 1) as f32;
                expected_scores.push(result.items[position].score);
                if position < case.within_top_k.unwrap_or(1) {
                    recall += 1;
                }
            } else {
                failures.push(ModuleEvaluationFailure {
                    case_id: case.id.clone(),
                    message: format!("expected item `{expected}` was not retrieved"),
                    actual_top_1: actual.clone(),
                });
            }
        }
        if let Some(margin) = result.trace.thresholds.first_to_second_margin {
            margins.push(margin);
        }
    }
    let count = cases.len();
    let divisor = count.max(1) as f32;
    ModuleEvaluationReport {
        metrics: RetrievalMetrics {
            case_count: count,
            accuracy_at_1: top1 as f32 / divisor,
            recall_at_k: recall as f32 / divisor,
            mean_reciprocal_rank: reciprocal / divisor,
            mean_expected_item_score: (!expected_scores.is_empty())
                .then(|| expected_scores.iter().sum::<f32>() / expected_scores.len() as f32),
            mean_first_to_second_margin: (!margins.is_empty())
                .then(|| margins.iter().sum::<f32>() / margins.len() as f32),
            forbidden_top_1_count: forbidden,
            abstention_precision: (actual_abstentions > 0)
                .then(|| correct_abstentions as f32 / actual_abstentions as f32),
            abstention_recall: (expected_abstentions > 0)
                .then(|| correct_abstentions as f32 / expected_abstentions as f32),
            mean_embedding_latency_ms: embed_ms / count.max(1) as f64,
            mean_ranking_latency_ms: rank_ms / count.max(1) as f64,
        },
        failures,
    }
}
