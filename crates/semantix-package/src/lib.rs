//! Declarative model-package loading for Semantix.

use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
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
        let asset = resolve_package_asset(&root, &manifest.model.path, "model.path")?;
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

    /// Resolves and canonicalizes a relative asset file contained inside this package.
    ///
    /// # Errors
    ///
    /// Returns an error when `relative` is absolute, traverses parent directories, does not exist
    /// as a regular file, or resolves via symlink outside the package root.
    pub fn resolve_file(&self, relative: impl AsRef<Path>) -> Result<PathBuf> {
        resolve_package_asset(&self.root, relative.as_ref(), "package asset")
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

fn resolve_package_asset(root: &Path, relative: &Path, label: &str) -> Result<PathBuf> {
    if relative.as_os_str().is_empty()
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(SemanticError::InvalidManifest(format!(
            "{label} must stay inside its package"
        )));
    }
    let candidate = root.join(relative);
    if !candidate.is_file() {
        return Err(SemanticError::InvalidManifest(format!(
            "model asset `{}` does not exist",
            candidate.display()
        )));
    }
    let canonical = candidate.canonicalize()?;
    if !canonical.starts_with(root) {
        return Err(SemanticError::InvalidManifest(format!(
            "{label} must stay inside its package"
        )));
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_assets_outside_package() {
        let parent = std::env::temp_dir().join(format!("semantix-package-{}", std::process::id()));
        let _ = fs::remove_dir_all(&parent);
        let package = parent.join("package");
        fs::create_dir_all(&package).unwrap();
        let outside = parent.join("outside.onnx");
        fs::write(&outside, b"not-an-onnx").unwrap();
        fs::write(
            package.join("model.toml"),
            "adapter = 'raw'\ndecoder = 'tensor'\n[model]\nid = 'test'\nversion = '1'\npath = '../outside.onnx'\nformat = 'onnx'\n",
        )
        .unwrap();
        assert!(matches!(
            ModelPackage::load(&package),
            Err(SemanticError::InvalidManifest(message))
                if message.contains("must stay inside its package")
        ));

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, package.join("link.onnx")).unwrap();
            fs::write(
                package.join("model.toml"),
                "adapter = 'raw'\ndecoder = 'tensor'\n[model]\nid = 'test'\nversion = '1'\npath = 'link.onnx'\nformat = 'onnx'\n",
            )
            .unwrap();
            assert!(matches!(
                ModelPackage::load(&package),
                Err(SemanticError::InvalidManifest(message))
                    if message.contains("must stay inside its package")
            ));
        }

        fs::remove_dir_all(parent).unwrap();
    }
}
