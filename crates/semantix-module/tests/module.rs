//! End-to-end module behavior using a deterministic in-memory embedding pipeline.
use semantix_core::{
    DecodeContext, InputAdapter, LoadedModel, ModelDescriptor, ModelExecutor, ModelRegistration,
    ModelSource, OutputDecoder, Result as CoreResult, RuntimeInput, SemanticRuntime, SemanticValue,
    Tensor, TensorData, TensorMap,
};
use semantix_module::*;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

struct Adapter;
impl InputAdapter for Adapter {
    fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> CoreResult<TensorMap> {
        let texts: Vec<String> = match input {
            RuntimeInput::Text(text) => vec![text.clone()],
            RuntimeInput::TextBatch(texts) => texts.clone(),
            _ => unreachable!(),
        };
        let values = texts
            .iter()
            .flat_map(|text| match text.as_str() {
                "create" | "query-create" => [1.0, 0.0],
                "update" | "query-update" => [0.0, 1.0],
                _ => [0.5, 0.5],
            })
            .collect();
        Ok([(
            "input".into(),
            Tensor::new(vec![texts.len(), 2], TensorData::F32(values))?,
        )]
        .into())
    }
}
struct Model;
impl LoadedModel for Model {
    fn execute(&self, inputs: &TensorMap) -> CoreResult<TensorMap> {
        Ok([("output".into(), inputs["input"].clone())].into())
    }
}
struct Executor;
impl ModelExecutor for Executor {
    fn backend_name(&self) -> &'static str {
        "test"
    }
    fn load(&self, _: &ModelDescriptor) -> CoreResult<Box<dyn LoadedModel>> {
        Ok(Box::new(Model))
    }
}
struct Decoder;
impl OutputDecoder for Decoder {
    fn decode(&self, outputs: &TensorMap, _: &DecodeContext<'_>) -> CoreResult<SemanticValue> {
        let TensorData::F32(values) = &outputs["output"].data else {
            unreachable!()
        };
        if outputs["output"].shape[0] == 1 {
            Ok(SemanticValue::Embedding(semantix_core::EmbeddingResult {
                values: values.clone(),
            }))
        } else {
            Ok(SemanticValue::Embeddings(
                semantix_core::EmbeddingBatchResult {
                    values: values.chunks(2).map(<[f32]>::to_vec).collect(),
                },
            ))
        }
    }
}

fn registry() -> RuntimeRegistry {
    let descriptor = ModelDescriptor {
        id: "embedder".into(),
        version: "1".into(),
        source: ModelSource {
            path: PathBuf::new(),
            format: "test".into(),
        },
        inputs: vec![],
        outputs: vec![],
        metadata: BTreeMap::new(),
    };
    let runtime = SemanticRuntime::builder(Arc::new(Executor))
        .register_adapter("text", Arc::new(Adapter))
        .unwrap()
        .register_decoder("embedding", Arc::new(Decoder))
        .unwrap()
        .register_model(ModelRegistration {
            descriptor,
            adapter: "text".into(),
            decoder: "embedding".into(),
        })
        .unwrap()
        .build()
        .unwrap();
    let mut registry = RuntimeRegistry::new();
    registry
        .register(RegisteredEmbeddingRuntime {
            name: "sentence-encoder".into(),
            runtime: Arc::new(runtime),
            model_id: "embedder".into(),
            model_fingerprint: "test-v1".into(),
        })
        .unwrap();
    registry
}
fn source() -> SemanticModuleSource {
    SemanticModuleSource {
        manifest: SemanticModuleManifest {
            id: ModuleId::new("example"),
            version: ModuleVersion::new("1.0.0"),
            format_version: 1,
            embedding: EmbeddingBinding {
                runtime: "sentence-encoder".into(),
                expected_dimensions: Some(2),
            },
            ranking: RankingConfiguration {
                document_limit: 32,
                item_limit: 8,
                aggregation: AggregationMethod::WeightedMaximum,
                minimum_score: Some(0.1),
                minimum_margin: None,
                weights: SourceWeights {
                    description: 1.0,
                    example: 0.9,
                },
            },
        },
        collections: vec![SemanticCollection {
            id: CollectionId::new("actions"),
            items: vec![
                SemanticItem {
                    id: ItemId::new("reminder.update"),
                    description: "update".into(),
                    examples: vec![],
                    contrasts: vec!["create".into()],
                    metadata: serde_json::json!({"application_ref": "reminder.update"})
                        .as_object()
                        .unwrap()
                        .clone(),
                },
                SemanticItem {
                    id: ItemId::new("reminder.create"),
                    description: "create".into(),
                    examples: vec!["create".into()],
                    contrasts: vec!["update".into()],
                    metadata: serde_json::Map::new(),
                },
            ],
        }],
        evaluations: vec![],
    }
}

#[test]
fn documents_are_positive_only_and_stable() {
    let source = source();
    let documents = generate_documents(&source);
    assert_eq!(documents.len(), 3);
    assert!(documents.iter().all(|document| document.text != "update"
        || document.source_kind == SemanticSourceKind::Description));
    assert!(documents.iter().all(|document| document.text != "create"
        || document.source_kind != SemanticSourceKind::PositiveExample
        || document.source_index == Some(0)));
}
#[test]
fn compiles_serializes_and_ranks_with_evidence() {
    let registry = registry();
    let compiled = SemanticModuleCompiler::new(&registry)
        .compile(source())
        .unwrap();
    let path = std::env::temp_dir().join(format!("semantix-module-{}.semx", std::process::id()));
    write_compiled(&path, &compiled).unwrap();
    let loaded = LoadedSemanticModule::load(&path).unwrap();
    let collection = CollectionId::new("actions");
    let result = loaded
        .rank(
            &registry,
            SemanticRankRequest {
                collection: &collection,
                query: "query-create",
                limit: None,
            },
        )
        .unwrap();
    assert_eq!(result.items[0].item_id.as_str(), "reminder.create");
    assert_ne!(result.items[0].evidence.len(), 0);
    assert_eq!(
        result.items[0]
            .metadata
            .get("application_ref")
            .and_then(serde_json::Value::as_str),
        None
    );
    std::fs::remove_file(path).unwrap();
}
#[test]
fn invalid_source_and_corrupt_artifact_are_rejected() {
    let mut invalid = source();
    invalid.collections[0].items[0].description.clear();
    assert!(validate_source(&invalid).is_err());
    let path = std::env::temp_dir().join(format!(
        "semantix-module-corrupt-{}.semx",
        std::process::id()
    ));
    std::fs::write(&path, b"bad").unwrap();
    assert!(read_compiled(&path).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn aggregation_and_abstention_are_deterministic() {
    let weights = SourceWeights {
        description: 1.0,
        example: 0.5,
    };
    let scores = [
        (SemanticSourceKind::Description, 0.6),
        (SemanticSourceKind::PositiveExample, 0.9),
    ];
    assert!(
        (aggregate(&AggregationMethod::Maximum, &weights, &scores).unwrap() - 0.9).abs()
            < f32::EPSILON
    );
    assert!(
        (aggregate(&AggregationMethod::MeanTopK { k: 2 }, &weights, &scores).unwrap() - 0.75).abs()
            < f32::EPSILON
    );
    assert!(
        (aggregate(&AggregationMethod::WeightedMaximum, &weights, &scores).unwrap() - 0.6).abs()
            < f32::EPSILON
    );

    let registry = registry();
    let mut source = source();
    source.manifest.ranking.minimum_score = Some(0.8);
    let module = LoadedSemanticModule::new(
        SemanticModuleCompiler::new(&registry)
            .compile(source)
            .unwrap(),
    )
    .unwrap();
    let collection = CollectionId::new("actions");
    let result = module
        .rank(
            &registry,
            SemanticRankRequest {
                collection: &collection,
                query: "unknown",
                limit: None,
            },
        )
        .unwrap();
    assert_eq!(
        result.completion,
        SemanticRankCompletion::AbstainedBelowThreshold
    );
    assert_eq!(result.items[0].item_id.as_str(), "reminder.create");
}
