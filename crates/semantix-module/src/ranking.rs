use crate::{
    CollectionId, ItemId, LoadedSemanticModule, ModuleError, RankingThresholdTrace, Result,
    SemanticMatchEvidence, SemanticMetadata, SemanticRankTimings, SemanticRankTrace, aggregate,
    compiler::{RuntimeRegistry, embed_batch, normalize_embedding},
    weighted_score,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, time::Instant};

/// A request to rank a query in one collection.
pub struct SemanticRankRequest<'a> {
    pub collection: &'a CollectionId,
    pub query: &'a str,
    pub limit: Option<usize>,
}
/// Completion state after thresholds are evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SemanticRankCompletion {
    Ranked,
    AbstainedBelowThreshold,
    AbstainedInsufficientMargin,
    NoCandidates,
}
/// A ranked opaque application item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankedSemanticItem {
    pub item_id: ItemId,
    pub score: f32,
    pub metadata: SemanticMetadata,
    pub evidence: Vec<SemanticMatchEvidence>,
}
/// Rankings, abstention result, and non-sensitive execution trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticRankResult {
    pub items: Vec<RankedSemanticItem>,
    pub completion: SemanticRankCompletion,
    pub trace: SemanticRankTrace,
}

impl LoadedSemanticModule {
    /// Embeds a query through the configured named runtime and ranks matching documents.
    pub fn rank(
        &self,
        registry: &RuntimeRegistry,
        request: SemanticRankRequest<'_>,
    ) -> Result<SemanticRankResult> {
        if request.query.trim().is_empty() {
            return Err(ModuleError::Validation("query must not be empty".into()));
        }
        let collection = self.collections.get(request.collection).ok_or_else(|| {
            ModuleError::Validation(format!("unknown collection `{}`", request.collection))
        })?;
        let header = &self.module.header;
        let runtime = registry.get(&header.embedding_runtime).ok_or_else(|| {
            ModuleError::Runtime(format!(
                "named runtime `{}` is not registered",
                header.embedding_runtime
            ))
        })?;
        if runtime.model_fingerprint != header.embedding_model_fingerprint {
            return Err(ModuleError::Runtime(
                "configured embedding runtime fingerprint is incompatible with compiled module"
                    .into(),
            ));
        }
        let embedding_started = Instant::now();
        let query = normalize_embedding(
            embed_batch(runtime, vec![request.query.into()])?
                .into_iter()
                .next()
                .ok_or_else(|| {
                    ModuleError::Runtime("embedding runtime returned no query embedding".into())
                })?,
        )?;
        let embedding_time = embedding_started.elapsed();
        if query.len() != header.embedding_dimensions {
            return Err(ModuleError::Runtime(format!(
                "query embedding dimensions {} do not match compiled dimensions {}",
                query.len(),
                header.embedding_dimensions
            )));
        }
        let ranking_started = Instant::now();
        let mut matches: Vec<_> = collection
            .documents
            .iter()
            .map(|document| {
                let similarity = dot(&query, &document.embedding)?;
                Ok((document, similarity))
            })
            .collect::<Result<Vec<_>>>()?;
        matches.sort_by(
            |(left_document, left_score), (right_document, right_score)| {
                right_score
                    .total_cmp(left_score)
                    .then_with(|| left_document.identity.cmp(&right_document.identity))
            },
        );
        matches.truncate(header.ranking.document_limit);
        let compared_document_count = matches.len();
        let mut grouped: BTreeMap<ItemId, Vec<(&crate::CompiledSemanticDocument, f32)>> =
            BTreeMap::new();
        for (document, similarity) in matches {
            grouped
                .entry(document.identity.item_id.clone())
                .or_default()
                .push((document, similarity));
        }
        let mut items = Vec::new();
        for (item_id, documents) in grouped {
            let scores = documents
                .iter()
                .map(|(document, score)| (document.identity.source_kind, *score))
                .collect::<Vec<_>>();
            let score = aggregate(
                &header.ranking.aggregation,
                &header.ranking.weights,
                &scores,
            )?;
            let item = collection.items.get(&item_id).ok_or_else(|| {
                ModuleError::CorruptArtifact("document references unknown item".into())
            })?;
            let mut evidence = documents
                .into_iter()
                .map(|(document, similarity)| SemanticMatchEvidence {
                    source_kind: document.identity.source_kind,
                    source_index: document.identity.source_index,
                    source_hash: document.source_hash.clone(),
                    similarity,
                    weighted_score: weighted_score(
                        document.identity.source_kind,
                        similarity,
                        &header.ranking.weights,
                    ),
                })
                .collect::<Vec<_>>();
            evidence.sort_by(|left, right| {
                right
                    .weighted_score
                    .total_cmp(&left.weighted_score)
                    .then_with(|| left.source_hash.cmp(&right.source_hash))
            });
            items.push(RankedSemanticItem {
                item_id,
                score,
                metadata: item.metadata.clone(),
                evidence,
            });
        }
        items.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.item_id.cmp(&right.item_id))
        });
        let candidate_item_count = items.len();
        let limit = request
            .limit
            .unwrap_or(header.ranking.item_limit)
            .min(header.ranking.item_limit);
        items.truncate(limit);
        let best_score = items.first().map(|item| item.score);
        let margin = if items.len() > 1 {
            Some(items[0].score - items[1].score)
        } else {
            None
        };
        let completion = if items.is_empty() {
            SemanticRankCompletion::NoCandidates
        } else if header
            .ranking
            .minimum_score
            .is_some_and(|threshold| best_score.expect("nonempty") < threshold)
        {
            SemanticRankCompletion::AbstainedBelowThreshold
        } else if header
            .ranking
            .minimum_margin
            .is_some_and(|threshold| margin.unwrap_or(f32::INFINITY) < threshold)
        {
            SemanticRankCompletion::AbstainedInsufficientMargin
        } else {
            SemanticRankCompletion::Ranked
        };
        let ranking_time = ranking_started.elapsed();
        Ok(SemanticRankResult {
            items,
            completion,
            trace: SemanticRankTrace {
                module_id: header.module_id.clone(),
                module_version: header.module_version.clone(),
                collection_id: request.collection.clone(),
                embedding_runtime: header.embedding_runtime.clone(),
                embedding_model_fingerprint: header.embedding_model_fingerprint.clone(),
                document_count: collection.documents.len(),
                compared_document_count,
                candidate_item_count,
                thresholds: RankingThresholdTrace {
                    minimum_score: header.ranking.minimum_score,
                    minimum_margin: header.ranking.minimum_margin,
                    best_score,
                    first_to_second_margin: margin,
                },
                timings: SemanticRankTimings {
                    embedding: embedding_time,
                    ranking: ranking_time,
                },
            },
        })
    }
}
fn dot(left: &[f32], right: &[f32]) -> Result<f32> {
    if left.len() != right.len() || left.iter().chain(right).any(|value| !value.is_finite()) {
        return Err(ModuleError::Runtime(
            "embedding vectors must have equal finite dimensions".into(),
        ));
    }
    let score: f32 = left
        .iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum();
    if score.is_finite() {
        Ok(score)
    } else {
        Err(ModuleError::Runtime(
            "embedding similarity is not finite".into(),
        ))
    }
}
