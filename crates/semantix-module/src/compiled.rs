use crate::{
    ContentHash, RankingConfiguration, SemanticCollection, SemanticDocumentIdentity,
    SemanticEvaluationCase,
};
use serde::{Deserialize, Serialize};

/// Versioned compiled-module metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledModuleHeader {
    pub format_version: u32,
    pub module_id: crate::ModuleId,
    pub module_version: crate::ModuleVersion,
    pub source_hash: ContentHash,
    pub embedding_runtime: String,
    pub embedding_model_fingerprint: String,
    pub embedding_dimensions: usize,
    pub ranking: RankingConfiguration,
}
/// A compiled collection, preserving opaque item metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledCollection {
    pub id: crate::CollectionId,
    pub items: Vec<CompiledSemanticItem>,
}
/// A compiled item and preserved metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledSemanticItem {
    pub id: crate::ItemId,
    pub metadata: crate::SemanticMetadata,
}
/// A precomputed document embedding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledSemanticDocument {
    pub identity: SemanticDocumentIdentity,
    pub source_hash: ContentHash,
    pub embedding: Vec<f32>,
}
/// A self-contained semantic-module artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledSemanticModule {
    pub header: CompiledModuleHeader,
    pub collections: Vec<CompiledCollection>,
    pub documents: Vec<CompiledSemanticDocument>,
    pub evaluations: Vec<SemanticEvaluationCase>,
}
impl From<&SemanticCollection> for CompiledCollection {
    fn from(value: &SemanticCollection) -> Self {
        Self {
            id: value.id.clone(),
            items: value
                .items
                .iter()
                .map(|item| CompiledSemanticItem {
                    id: item.id.clone(),
                    metadata: item.metadata.clone(),
                })
                .collect(),
        }
    }
}
