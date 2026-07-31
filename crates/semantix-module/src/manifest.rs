use crate::{Result, error::ModuleError, source::*};
use serde::Deserialize;
use std::{fs, path::Path};

/// Loads a module from a `semantic.toml` directory or a single TOML file.
pub fn load_source(path: impl AsRef<Path>) -> Result<SemanticModuleSource> {
    let path = path.as_ref();
    let manifest_path = if path.is_dir() {
        path.join("semantic.toml")
    } else {
        path.to_path_buf()
    };
    let raw: RawSource = toml::from_str(&read_bounded_text(&manifest_path)?)?;
    let evaluations = if path.is_dir() && path.join("evaluations.toml").is_file() {
        let text = read_bounded_text(&path.join("evaluations.toml"))?;
        toml::from_str::<RawEvaluations>(&text)?
            .cases
            .into_iter()
            .map(Into::into)
            .collect()
    } else {
        Vec::new()
    };
    let ranking = raw
        .ranking
        .map(RawRanking::into_config)
        .transpose()?
        .unwrap_or_default();
    Ok(canonical_source(SemanticModuleSource {
        manifest: SemanticModuleManifest {
            id: ModuleId(raw.semantic_module.id),
            version: ModuleVersion(raw.semantic_module.version),
            format_version: raw.semantic_module.format_version,
            embedding: EmbeddingBinding {
                runtime: raw.embedding.runtime,
                expected_dimensions: raw.embedding.expected_dimensions,
            },
            ranking,
        },
        collections: raw
            .collections
            .into_iter()
            .map(|collection| {
                Ok(SemanticCollection {
                    id: CollectionId(collection.id),
                    items: collection
                        .items
                        .into_iter()
                        .map(|item| {
                            Ok(SemanticItem {
                                id: ItemId(item.id),
                                description: item.description.unwrap_or_default(),
                                examples: item.examples,
                                contrasts: item.contrasts,
                                metadata: metadata_from_toml(
                                    item.metadata
                                        .unwrap_or(toml::Value::Table(Default::default())),
                                )?,
                            })
                        })
                        .collect::<Result<_>>()?,
                })
            })
            .collect::<Result<_>>()?,
        evaluations,
    }))
}
const MAX_SOURCE_FILE_BYTES: u64 = 16 * 1024 * 1024;
fn read_bounded_text(path: &Path) -> Result<String> {
    if fs::metadata(path)?.len() > MAX_SOURCE_FILE_BYTES {
        return Err(ModuleError::Validation(format!(
            "source file `{}` exceeds 16 MiB limit",
            path.display()
        )));
    }
    Ok(fs::read_to_string(path)?)
}

#[derive(Deserialize)]
struct RawSource {
    semantic_module: RawModule,
    embedding: RawEmbedding,
    ranking: Option<RawRanking>,
    #[serde(default)]
    collections: Vec<RawCollection>,
}
#[derive(Deserialize)]
struct RawModule {
    id: String,
    version: String,
    format_version: u32,
}
#[derive(Deserialize)]
struct RawEmbedding {
    runtime: String,
    expected_dimensions: Option<usize>,
}
#[derive(Deserialize)]
struct RawCollection {
    id: String,
    #[serde(default)]
    items: Vec<RawItem>,
}
#[derive(Deserialize)]
struct RawItem {
    id: String,
    description: Option<String>,
    #[serde(default)]
    examples: Vec<String>,
    #[serde(default)]
    contrasts: Vec<String>,
    metadata: Option<toml::Value>,
}
#[derive(Deserialize)]
struct RawRanking {
    document_limit: Option<usize>,
    item_limit: Option<usize>,
    aggregation: Option<String>,
    top_k: Option<usize>,
    minimum_score: Option<f32>,
    minimum_margin: Option<f32>,
    weights: Option<RawWeights>,
}
#[derive(Deserialize)]
struct RawWeights {
    description: Option<f32>,
    example: Option<f32>,
}
impl RawRanking {
    fn into_config(self) -> Result<RankingConfiguration> {
        let mut config = RankingConfiguration::default();
        config.document_limit = self.document_limit.unwrap_or(config.document_limit);
        config.item_limit = self.item_limit.unwrap_or(config.item_limit);
        config.minimum_score = self.minimum_score;
        config.minimum_margin = self.minimum_margin;
        if let Some(weights) = self.weights {
            config.weights.description = weights.description.unwrap_or(config.weights.description);
            config.weights.example = weights.example.unwrap_or(config.weights.example);
        };
        if let Some(method) = self.aggregation {
            config.aggregation = match method.as_str() {
                "maximum" | "max" => AggregationMethod::Maximum,
                "mean-top-k" => AggregationMethod::MeanTopK {
                    k: self.top_k.unwrap_or(3),
                },
                "weighted-max" => AggregationMethod::WeightedMaximum,
                _ => {
                    return Err(ModuleError::Validation(format!(
                        "unknown aggregation `{method}`"
                    )));
                }
            };
        };
        Ok(config)
    }
}
#[derive(Deserialize)]
struct RawEvaluations {
    #[serde(default)]
    cases: Vec<RawEvaluation>,
}
#[derive(Deserialize)]
struct RawEvaluation {
    id: String,
    collection: String,
    query: String,
    expected_item: Option<String>,
    within_top_k: Option<usize>,
    #[serde(default)]
    forbidden_top_1: Vec<String>,
    #[serde(default)]
    expected_abstention: bool,
}
impl From<RawEvaluation> for SemanticEvaluationCase {
    fn from(value: RawEvaluation) -> Self {
        Self {
            id: value.id,
            collection: CollectionId(value.collection),
            query: value.query,
            expected_item: value.expected_item.map(ItemId),
            within_top_k: value.within_top_k,
            forbidden_top_1: value.forbidden_top_1.into_iter().map(ItemId).collect(),
            expected_abstention: value.expected_abstention,
        }
    }
}
