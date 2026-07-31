use crate::{CompiledSemanticModule, ModuleError, Result, content_hash};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
const MAGIC: &[u8; 8] = b"SEMX\0\0\0\x01";
const HEADER_LEN: usize = 8 + 4 + 8 + 32;
const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

/// Persists a compiled module using a versioned, length-delimited, checksummed encoding.
pub fn write_compiled(path: impl AsRef<Path>, module: &CompiledSemanticModule) -> Result<()> {
    validate_compiled(module)?;
    let payload = serde_json::to_vec(module)?;
    if payload.len() > MAX_ARTIFACT_BYTES {
        return Err(ModuleError::Validation(
            "compiled module exceeds 64 MiB artifact limit".into(),
        ));
    }
    let mut bytes = Vec::with_capacity(HEADER_LEN + payload.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    let hash = sha256_bytes(&payload);
    bytes.extend_from_slice(&hash);
    bytes.extend_from_slice(&payload);
    let path = path.as_ref();
    let temporary = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|value| value.to_str())
            .unwrap_or("semx")
    ));
    fs::write(&temporary, bytes)?;
    fs::rename(temporary, path)?;
    Ok(())
}

/// Loads and validates a bounded compiled-module artifact.
pub fn read_compiled(path: impl AsRef<Path>) -> Result<CompiledSemanticModule> {
    let metadata = fs::metadata(path.as_ref())?;
    if metadata.len() > (HEADER_LEN + MAX_ARTIFACT_BYTES) as u64 {
        return Err(ModuleError::CorruptArtifact(
            "artifact exceeds 64 MiB limit".into(),
        ));
    }
    let bytes = fs::read(path)?;
    if bytes.len() < HEADER_LEN {
        return Err(ModuleError::CorruptArtifact("truncated header".into()));
    }
    if &bytes[..8] != MAGIC {
        return Err(ModuleError::CorruptArtifact("invalid magic header".into()));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("checked header"));
    if version != 1 {
        return Err(ModuleError::CorruptArtifact(format!(
            "unsupported artifact format version {version}"
        )));
    }
    let length = u64::from_le_bytes(bytes[12..20].try_into().expect("checked header"));
    let length = usize::try_from(length).map_err(|_| {
        ModuleError::CorruptArtifact("payload length exceeds platform limit".into())
    })?;
    if length > MAX_ARTIFACT_BYTES || bytes.len() != HEADER_LEN + length {
        return Err(ModuleError::CorruptArtifact(
            "invalid payload length".into(),
        ));
    }
    let expected = &bytes[20..52];
    let payload = &bytes[HEADER_LEN..];
    if sha256_bytes(payload).as_slice() != expected {
        return Err(ModuleError::CorruptArtifact(
            "artifact content hash mismatch".into(),
        ));
    }
    let module: CompiledSemanticModule = serde_json::from_slice(payload)?;
    validate_compiled(&module)?;
    Ok(module)
}

/// Returns an artifact content hash for reporting and cache keys.
#[must_use]
pub fn artifact_hash(module: &CompiledSemanticModule) -> Result<crate::ContentHash> {
    Ok(content_hash(&serde_json::to_vec(module)?))
}
fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}
pub(crate) fn validate_compiled(module: &CompiledSemanticModule) -> Result<()> {
    if module.header.format_version != 1 || module.header.embedding_dimensions == 0 {
        return Err(ModuleError::CorruptArtifact(
            "invalid compiled-module header".into(),
        ));
    }
    let mut collections = BTreeSet::new();
    let mut identities = BTreeSet::new();
    for collection in &module.collections {
        if !collections.insert(collection.id.clone()) || collection.items.is_empty() {
            return Err(ModuleError::CorruptArtifact(
                "duplicate or empty compiled collection".into(),
            ));
        }
        let mut items = BTreeSet::new();
        for item in &collection.items {
            if !items.insert(item.id.clone()) {
                return Err(ModuleError::CorruptArtifact(
                    "duplicate compiled item ID".into(),
                ));
            }
        }
    }
    for document in &module.documents {
        if document.embedding.len() != module.header.embedding_dimensions
            || document.embedding.iter().any(|value| !value.is_finite())
        {
            return Err(ModuleError::CorruptArtifact(
                "invalid compiled embedding".into(),
            ));
        }
        if !identities.insert(document.identity.clone()) {
            return Err(ModuleError::CorruptArtifact(
                "duplicate compiled document identity".into(),
            ));
        }
    }
    Ok(())
}

/// An immutable in-memory module with collections indexed for ranking.
pub struct LoadedSemanticModule {
    pub(crate) module: CompiledSemanticModule,
    pub(crate) collections: BTreeMap<crate::CollectionId, LoadedCollection>,
}
/// A collection indexed for matching.
pub struct LoadedCollection {
    pub(crate) items: BTreeMap<crate::ItemId, crate::CompiledSemanticItem>,
    pub(crate) documents: Vec<crate::CompiledSemanticDocument>,
}
impl LoadedSemanticModule {
    /// Creates a loaded module from an already-validated compiled artifact.
    pub fn new(module: CompiledSemanticModule) -> Result<Self> {
        validate_compiled(&module)?;
        let mut collections = BTreeMap::new();
        for collection in &module.collections {
            let items = collection
                .items
                .iter()
                .map(|item| (item.id.clone(), item.clone()))
                .collect();
            let documents = module
                .documents
                .iter()
                .filter(|document| document.identity.collection_id == collection.id)
                .cloned()
                .collect();
            collections.insert(collection.id.clone(), LoadedCollection { items, documents });
        }
        Ok(Self {
            module,
            collections,
        })
    }
    /// Reads a compiled artifact from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::new(read_compiled(path)?)
    }
    /// Borrows its compiled header.
    #[must_use]
    pub fn header(&self) -> &crate::CompiledModuleHeader {
        &self.module.header
    }
    /// Borrows its module-owned evaluation cases.
    #[must_use]
    pub fn evaluations(&self) -> &[crate::SemanticEvaluationCase] {
        &self.module.evaluations
    }
}
