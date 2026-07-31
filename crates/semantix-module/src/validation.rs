use crate::{AggregationMethod, ModuleError, Result, SemanticModuleSource, canonical_source};
use std::collections::BTreeSet;

/// Validates a source module without invoking a model.
pub fn validate_source(source: &SemanticModuleSource) -> Result<()> {
    let source = canonical_source(source.clone());
    if source.manifest.format_version != 1 {
        return Err(ModuleError::Validation(format!(
            "unsupported format version {}",
            source.manifest.format_version
        )));
    }
    required("semantic_module.id", source.manifest.id.as_str())?;
    required("semantic_module.version", source.manifest.version.as_str())?;
    if !is_version(source.manifest.version.as_str()) {
        return Err(ModuleError::Validation(
            "semantic_module.version must use numeric dot-separated segments".into(),
        ));
    }
    required("embedding.runtime", &source.manifest.embedding.runtime)?;
    let ranking = &source.manifest.ranking;
    if ranking.document_limit == 0 || ranking.item_limit == 0 {
        return Err(ModuleError::Validation(
            "ranking limits must be at least 1".into(),
        ));
    }
    if matches!(ranking.aggregation, AggregationMethod::MeanTopK { k: 0 }) {
        return Err(ModuleError::Validation("mean-top-k requires k >= 1".into()));
    }
    for (name, value) in [
        ("minimum_score", ranking.minimum_score),
        ("minimum_margin", ranking.minimum_margin),
    ] {
        if let Some(value) = value
            && (!value.is_finite() || value < 0.0)
        {
            return Err(ModuleError::Validation(format!(
                "ranking.{name} must be finite and non-negative"
            )));
        }
    }
    for (name, value) in [
        ("description", ranking.weights.description),
        ("example", ranking.weights.example),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(ModuleError::Validation(format!(
                "ranking.weights.{name} must be finite and non-negative"
            )));
        }
    }
    if source.collections.is_empty() {
        return Err(ModuleError::Validation(
            "module must contain at least one collection".into(),
        ));
    }
    const MAX_DOCUMENTS: usize = 50_000;
    const MAX_TEXT_BYTES: usize = 64 * 1024;
    let mut document_count = 0usize;
    let mut collections = BTreeSet::new();
    for collection in &source.collections {
        required("collection.id", collection.id.as_str())?;
        if !collections.insert(collection.id.clone()) {
            return Err(ModuleError::Validation(format!(
                "duplicate collection id `{}`",
                collection.id
            )));
        }
        if collection.items.is_empty() {
            return Err(ModuleError::Validation(format!(
                "collection `{}` is empty",
                collection.id
            )));
        }
        let mut items = BTreeSet::new();
        for item in &collection.items {
            required("item.id", item.id.as_str())?;
            if !items.insert(item.id.clone()) {
                return Err(ModuleError::Validation(format!(
                    "duplicate item id `{}` in collection `{}`",
                    item.id, collection.id
                )));
            }
            if item.description.trim().is_empty()
                && item
                    .examples
                    .iter()
                    .all(|example| example.trim().is_empty())
            {
                return Err(ModuleError::Validation(format!(
                    "item `{}` has neither description nor examples",
                    item.id
                )));
            }
            if item
                .examples
                .iter()
                .any(|example| example.trim().is_empty())
            {
                return Err(ModuleError::Validation(format!(
                    "item `{}` has an empty example",
                    item.id
                )));
            }
            for text in std::iter::once(&item.description)
                .chain(item.examples.iter())
                .chain(item.contrasts.iter())
            {
                if text.len() > MAX_TEXT_BYTES {
                    return Err(ModuleError::Validation(format!(
                        "item `{}` text exceeds 64 KiB limit",
                        item.id
                    )));
                }
            }
            document_count = document_count.saturating_add(
                usize::from(!item.description.trim().is_empty()) + item.examples.len(),
            );
            if document_count > MAX_DOCUMENTS {
                return Err(ModuleError::Validation(
                    "module exceeds 50,000 semantic-document limit".into(),
                ));
            }
        }
    }
    for case in &source.evaluations {
        required("evaluation.id", &case.id)?;
        if !collections.contains(&case.collection) {
            return Err(ModuleError::Validation(format!(
                "evaluation `{}` references unknown collection `{}`",
                case.id, case.collection
            )));
        }
        let collection = source
            .collections
            .iter()
            .find(|item| item.id == case.collection)
            .expect("verified collection");
        if let Some(expected) = &case.expected_item
            && !collection.items.iter().any(|item| &item.id == expected)
        {
            return Err(ModuleError::Validation(format!(
                "evaluation `{}` references unknown expected item `{expected}`",
                case.id
            )));
        }
        if case.expected_abstention && case.expected_item.is_some() {
            return Err(ModuleError::Validation(format!(
                "evaluation `{}` cannot expect both an item and abstention",
                case.id
            )));
        }
    }
    Ok(())
}

fn required(name: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        Err(ModuleError::Validation(format!("{name} must not be empty")))
    } else {
        Ok(())
    }
}
fn is_version(value: &str) -> bool {
    !value.is_empty()
        && value
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}
