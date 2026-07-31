use crate::{CollectionId, ContentHash, ItemId, ModuleId, ModuleVersion, SemanticModuleSource};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The positive source type represented by a semantic document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SemanticSourceKind {
    /// Item description.
    Description,
    /// Positive item example.
    PositiveExample,
}

/// Stable identity for a source document, excluding its embedding.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SemanticDocumentIdentity {
    pub module_id: ModuleId,
    pub module_version: ModuleVersion,
    pub collection_id: CollectionId,
    pub item_id: ItemId,
    pub source_kind: SemanticSourceKind,
    pub source_index: Option<usize>,
}

/// A positive semantic text to compile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticDocument {
    pub module_id: ModuleId,
    pub module_version: ModuleVersion,
    pub collection_id: CollectionId,
    pub item_id: ItemId,
    pub source_kind: SemanticSourceKind,
    pub source_index: Option<usize>,
    pub source_hash: ContentHash,
    pub text: String,
}
impl SemanticDocument {
    /// Returns the stable document identity.
    #[must_use]
    pub fn identity(&self) -> SemanticDocumentIdentity {
        SemanticDocumentIdentity {
            module_id: self.module_id.clone(),
            module_version: self.module_version.clone(),
            collection_id: self.collection_id.clone(),
            item_id: self.item_id.clone(),
            source_kind: self.source_kind,
            source_index: self.source_index,
        }
    }
}

/// Generates descriptions and positive examples in canonical source order.
#[must_use]
pub fn generate_documents(source: &SemanticModuleSource) -> Vec<SemanticDocument> {
    let mut documents = Vec::new();
    for collection in &source.collections {
        for item in &collection.items {
            if !item.description.trim().is_empty() {
                documents.push(document(
                    source,
                    collection,
                    item,
                    SemanticSourceKind::Description,
                    None,
                    &item.description,
                ));
            }
            for (index, example) in item.examples.iter().enumerate() {
                documents.push(document(
                    source,
                    collection,
                    item,
                    SemanticSourceKind::PositiveExample,
                    Some(index),
                    example,
                ));
            }
        }
    }
    documents
}
fn document(
    source: &SemanticModuleSource,
    collection: &crate::SemanticCollection,
    item: &crate::SemanticItem,
    source_kind: SemanticSourceKind,
    source_index: Option<usize>,
    text: &str,
) -> SemanticDocument {
    SemanticDocument {
        module_id: source.manifest.id.clone(),
        module_version: source.manifest.version.clone(),
        collection_id: collection.id.clone(),
        item_id: item.id.clone(),
        source_kind,
        source_index,
        source_hash: content_hash(text.as_bytes()),
        text: text.into(),
    }
}
/// Computes the stable lowercase hexadecimal SHA-256 hash of bytes.
#[must_use]
pub fn content_hash(bytes: &[u8]) -> ContentHash {
    ContentHash(format!("{:x}", Sha256::digest(bytes)))
}
