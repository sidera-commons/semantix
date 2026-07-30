//! Declarative model-package loading for Semantix.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use semantix_core::{
    ModelDescriptor, ModelInput, ModelOutput, ModelRegistration, ModelSource, Result, SemanticError,
};
use serde::Deserialize;

/// A validated model package rooted at a local directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPackage {
    root: PathBuf,
    registration: ModelRegistration,
}

impl ModelPackage {
    /// Loads and validates `model.toml` in `root`.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest is unreadable, invalid, or refers outside the package.
    pub fn load(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().canonicalize()?;
        let manifest_path = root.join("model.toml");
        let text = fs::read_to_string(&manifest_path)?;
        let manifest: Manifest = toml::from_str(&text)
            .map_err(|error| SemanticError::InvalidManifest(error.to_string()))?;
        let asset = root.join(&manifest.model.path);
        if !asset.starts_with(&root) {
            return Err(SemanticError::InvalidManifest(
                "model.path must stay inside its package".into(),
            ));
        }
        if !asset.is_file() {
            return Err(SemanticError::InvalidManifest(format!(
                "model asset `{}` does not exist",
                asset.display()
            )));
        }
        if manifest.model.id.trim().is_empty()
            || manifest.model.version.trim().is_empty()
            || manifest.adapter.trim().is_empty()
            || manifest.decoder.trim().is_empty()
        {
            return Err(SemanticError::InvalidManifest(
                "model id, version, adapter, and decoder must not be empty".into(),
            ));
        }
        let descriptor = ModelDescriptor {
            id: manifest.model.id,
            version: manifest.model.version,
            source: ModelSource {
                path: asset,
                format: manifest.model.format,
            },
            inputs: manifest.inputs.into_iter().map(ModelInput::from).collect(),
            outputs: manifest
                .outputs
                .into_iter()
                .map(ModelOutput::from)
                .collect(),
            metadata: manifest.metadata,
        };
        Ok(Self {
            root,
            registration: ModelRegistration {
                descriptor,
                adapter: manifest.adapter,
                decoder: manifest.decoder,
            },
        })
    }

    /// Absolute directory containing this package.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Runtime registration configured by this package.
    #[must_use]
    pub fn registration(&self) -> &ModelRegistration {
        &self.registration
    }

    /// Takes the runtime registration configured by this package.
    #[must_use]
    pub fn into_registration(self) -> ModelRegistration {
        self.registration
    }
}

#[derive(Debug, Deserialize)]
struct Manifest {
    model: ManifestModel,
    adapter: String,
    decoder: String,
    #[serde(default)]
    inputs: Vec<ManifestIo>,
    #[serde(default)]
    outputs: Vec<ManifestIo>,
    #[serde(default)]
    metadata: BTreeMap<String, String>,
}
#[derive(Debug, Deserialize)]
struct ManifestModel {
    id: String,
    version: String,
    path: PathBuf,
    format: String,
}
#[derive(Debug, Deserialize)]
struct ManifestIo {
    name: String,
    #[serde(default)]
    shape: Vec<Option<usize>>,
}
impl From<ManifestIo> for ModelInput {
    fn from(io: ManifestIo) -> Self {
        Self {
            name: io.name,
            shape: io.shape,
        }
    }
}
impl From<ManifestIo> for ModelOutput {
    fn from(io: ManifestIo) -> Self {
        Self {
            name: io.name,
            shape: io.shape,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_assets_outside_package() {
        let parent = std::env::temp_dir().join(format!("semantix-package-{}", std::process::id()));
        let package = parent.join("package");
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("model.toml"), "adapter = 'raw'\ndecoder = 'tensor'\n[model]\nid = 'test'\nversion = '1'\npath = '../outside.onnx'\nformat = 'onnx'\n").unwrap();
        assert!(matches!(
            ModelPackage::load(&package),
            Err(SemanticError::InvalidManifest(_))
        ));
        fs::remove_dir_all(parent).unwrap();
    }
}
