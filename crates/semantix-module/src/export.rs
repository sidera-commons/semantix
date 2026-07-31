use crate::{SemanticModuleSource, canonical_source};
use serde::{Deserialize, Serialize};
/// A deterministic training pair; Semantix only exports it and never trains on it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingPair {
    pub query: String,
    pub candidate: String,
    pub label: u8,
    pub item_id: crate::ItemId,
}
/// A deterministic contrastive training triplet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingTriplet {
    pub anchor: String,
    pub positive: String,
    pub negative: String,
    pub item_id: crate::ItemId,
}
/// Exports positive example/description pairs in canonical item and example order.
#[must_use]
pub fn export_pairs(source: &SemanticModuleSource) -> Vec<TrainingPair> {
    let source = canonical_source(source.clone());
    source
        .collections
        .iter()
        .flat_map(|collection| collection.items.iter())
        .flat_map(|item| {
            item.examples
                .iter()
                .filter(|_| !item.description.trim().is_empty())
                .map(|example| TrainingPair {
                    query: example.clone(),
                    candidate: item.description.clone(),
                    label: 1,
                    item_id: item.id.clone(),
                })
        })
        .collect()
}
/// Exports example/description/explicit-contrast triplets in canonical order.
#[must_use]
pub fn export_triplets(source: &SemanticModuleSource) -> Vec<TrainingTriplet> {
    let source = canonical_source(source.clone());
    source
        .collections
        .iter()
        .flat_map(|collection| collection.items.iter())
        .flat_map(|item| {
            item.examples.iter().flat_map(move |example| {
                item.contrasts
                    .iter()
                    .filter(|_| !item.description.trim().is_empty())
                    .map(move |contrast| TrainingTriplet {
                        anchor: example.clone(),
                        positive: item.description.clone(),
                        negative: contrast.clone(),
                        item_id: item.id.clone(),
                    })
            })
        })
        .collect()
}
