//! Command-line entry point for Semantix.

use std::{
    path::PathBuf,
    process::ExitCode,
    sync::Arc,
    time::{Duration, Instant},
};

use clap::{Parser, Subcommand, ValueEnum};
use semantix_adapters::{HfTokenizerAdapter, TokenTensorType};
use semantix_core::{
    ExecutionTimings, ModelExecutor, OutputDecoder, ProfiledSemanticResult, RuntimeInput,
    SemanticResult, SemanticRuntime, SemanticValue, Tensor, TensorData,
};
use semantix_decoders::{
    Embedder, MeanPoolingEmbeddingDecoder, TensorDecoder, cosine_similarity, rank_candidates,
};
use semantix_module::{
    CollectionId, LoadedSemanticModule, RegisteredEmbeddingRuntime, RuntimeRegistry,
    SemanticModuleCompiler, SemanticRankRequest, artifact_hash, export_pairs, export_triplets,
    load_source, read_compiled, validate_source, write_compiled,
};
use semantix_ort::{OrtExecutor, OrtTensorInfo, inspect_model};
use semantix_package::ModelPackage;

/// Inspects and validates local Semantix model packages.
#[derive(Debug, Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Debug, Subcommand)]
enum Command {
    /// Manage generic, opaque semantic modules.
    Module {
        #[command(subcommand)]
        command: ModuleCommand,
    },
    /// Read an ONNX graph's declared tensor inputs and outputs.
    InspectOnnx {
        /// Path to an ONNX model file.
        model: PathBuf,
    },
    /// Execute text through a fixed-length DistilBERT-style model package.
    Run {
        /// Directory containing `model.toml` and `tokenizer.json`.
        package: PathBuf,
        /// Text to tokenize and execute.
        text: String,
        /// Number of tensor values to display.
        #[arg(long, default_value_t = 12)]
        show: usize,
        /// Execution device to request from ONNX Runtime.
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
    },
    /// Compare two texts using an embedding model package.
    Compare {
        /// Directory containing `model.toml` and `tokenizer.json`.
        package: PathBuf,
        /// First text to compare.
        left: String,
        /// Second text to compare.
        right: String,
        /// Execution device to request from ONNX Runtime.
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
    },
    /// Rank candidate texts by semantic similarity to one query.
    Rank {
        /// Directory containing `model.toml` and `tokenizer.json`.
        package: PathBuf,
        /// Text used as the semantic query.
        query: String,
        /// One or more texts to rank against the query.
        candidates: Vec<String>,
        /// Execution device to request from ONNX Runtime.
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
        /// Maximum texts to embed in one ONNX execution.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
    },
    /// Measure local embedding, comparison, and retrieval performance.
    Benchmark {
        /// Directory containing an embedding `model.toml` and `tokenizer.json`.
        package: PathBuf,
        /// Number of times to run each warm operation before averaging.
        #[arg(long, default_value_t = 1)]
        iterations: usize,
        /// Execution device to request from ONNX Runtime.
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
        /// Maximum texts to embed in one ONNX execution for batched ranking.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
    },
    /// Validate a package and print its portable model descriptor.
    Inspect {
        /// Directory containing `model.toml`.
        package: PathBuf,
    },
    /// Validate a package without emitting a descriptor.
    Validate {
        /// Directory containing `model.toml`.
        package: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum ModuleCommand {
    /// Validate a semantic.toml module source without loading a model.
    Validate { path: PathBuf },
    /// Compile a source module using an embedding model package.
    Compile {
        path: PathBuf,
        #[arg(long)]
        models: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
    },
    /// Display compiled-module metadata.
    Inspect { compiled_module: PathBuf },
    /// Rank opaque items in a compiled module with a compatible embedding model package.
    Rank {
        compiled_module: PathBuf,
        #[arg(long)]
        models: PathBuf,
        #[arg(long)]
        collection: String,
        query: String,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
    },
    /// Evaluate the module's embedded regression cases.
    Evaluate {
        compiled_module: PathBuf,
        #[arg(long)]
        models: PathBuf,
        #[arg(long, value_enum, default_value_t = ExecutionDevice::Cpu)]
        device: ExecutionDevice,
        #[arg(long)]
        json: bool,
    },
    /// Export deterministic positive pairs as JSON.
    ExportPairs { path: PathBuf },
    /// Export deterministic contrastive triplets as JSON.
    ExportTriplets { path: PathBuf },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ExecutionDevice {
    /// Use ONNX Runtime's CPU execution provider.
    Cpu,
    /// Use the CUDA execution provider on device zero.
    Cuda,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(exit_code(error.as_ref()))
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    match Cli::parse().command {
        Command::Module { command } => module_command(command)?,
        Command::InspectOnnx { model } => {
            let contract = inspect_model(model)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "inputs": contract.inputs,
                    "outputs": contract.outputs,
                }))?
            );
        }
        Command::Run {
            package,
            text,
            show,
            device,
        } => run_text(package, text, show, device)?,
        Command::Compare {
            package,
            left,
            right,
            device,
        } => compare_text(package, left, right, device)?,
        Command::Rank {
            package,
            query,
            candidates,
            device,
            batch_size,
        } => rank_text(package, &query, &candidates, device, batch_size)?,
        Command::Benchmark {
            package,
            iterations,
            device,
            batch_size,
        } => benchmark_text(package, iterations, device, batch_size)?,
        Command::Inspect { package } => {
            let package = ModelPackage::load(package)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&package.registration().descriptor)?
            );
        }
        Command::Validate { package } => {
            let package = ModelPackage::load(package)?;
            println!(
                "valid: {} {}",
                package.registration().descriptor.id,
                package.registration().descriptor.version
            );
        }
    }
    Ok(())
}

fn exit_code(error: &(dyn std::error::Error + 'static)) -> u8 {
    if error.to_string() == "module evaluation regression" {
        return 4;
    }
    if let Some(error) = error.downcast_ref::<semantix_module::ModuleError>() {
        return match error {
            semantix_module::ModuleError::Validation(_) | semantix_module::ModuleError::Toml(_) => {
                2
            }
            semantix_module::ModuleError::Runtime(_) => 3,
            semantix_module::ModuleError::CorruptArtifact(_) => 5,
            _ => 1,
        };
    }
    1
}

#[allow(clippy::too_many_lines)]
fn module_command(command: ModuleCommand) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        ModuleCommand::Validate { path } => {
            let source = load_source(path)?;
            validate_source(&source)?;
            let document_count = semantix_module::generate_documents(&source).len();
            println!("module: {} {}", source.manifest.id, source.manifest.version);
            println!("collections: {}", source.collections.len());
            println!(
                "items: {}",
                source
                    .collections
                    .iter()
                    .map(|collection| collection.items.len())
                    .sum::<usize>()
            );
            println!("semantic documents: {document_count}");
            println!("evaluations: {}", source.evaluations.len());
            println!(
                "source hash: {}",
                semantix_module::content_hash(&serde_json::to_vec(&source)?)
            );
        }
        ModuleCommand::Compile {
            path,
            models,
            output,
            batch_size,
            device,
        } => {
            let started = Instant::now();
            let source = load_source(path)?;
            validate_source(&source)?;
            let registry = module_registry(models, &source.manifest.embedding.runtime, device)?;
            let module = SemanticModuleCompiler::new(&registry)
                .with_batch_size(batch_size)
                .compile(source)?;
            write_compiled(&output, &module)?;
            println!("compiled: {}", output.display());
            println!(
                "module: {} {}",
                module.header.module_id, module.header.module_version
            );
            println!("documents: {}", module.documents.len());
            println!("dimensions: {}", module.header.embedding_dimensions);
            println!("source hash: {}", module.header.source_hash);
            println!("total: {}", format_duration(started.elapsed()));
        }
        ModuleCommand::Inspect { compiled_module } => {
            let module = read_compiled(compiled_module)?;
            println!(
                "module: {} {}",
                module.header.module_id, module.header.module_version
            );
            println!("format version: {}", module.header.format_version);
            println!("embedding runtime: {}", module.header.embedding_runtime);
            println!(
                "embedding fingerprint: {}",
                module.header.embedding_model_fingerprint
            );
            println!("dimensions: {}", module.header.embedding_dimensions);
            println!("collections: {}", module.collections.len());
            println!(
                "items: {}",
                module
                    .collections
                    .iter()
                    .map(|collection| collection.items.len())
                    .sum::<usize>()
            );
            println!("documents: {}", module.documents.len());
            println!("evaluations: {}", module.evaluations.len());
            println!("ranking: {:?}", module.header.ranking);
            println!("source hash: {}", module.header.source_hash);
            println!("artifact hash: {}", artifact_hash(&module)?);
        }
        ModuleCommand::Rank {
            compiled_module,
            models,
            collection,
            query,
            limit,
            device,
        } => {
            let module = LoadedSemanticModule::load(compiled_module)?;
            let registry = module_registry(models, &module.header().embedding_runtime, device)?;
            let collection = CollectionId::new(collection);
            let result = module.rank(
                &registry,
                SemanticRankRequest {
                    collection: &collection,
                    query: &query,
                    limit,
                },
            )?;
            for (index, item) in result.items.iter().enumerate() {
                println!("{}. {}  {:.3}", index + 1, item.item_id, item.score);
                for evidence in &item.evidence {
                    println!(
                        "   {:?}{:?}  {:.3}",
                        evidence.source_kind, evidence.source_index, evidence.weighted_score
                    );
                }
            }
            println!("Completion: {:?}", result.completion);
            if let Some(margin) = result.trace.thresholds.first_to_second_margin {
                println!("Margin: {margin:.3}");
            }
        }
        ModuleCommand::Evaluate {
            compiled_module,
            models,
            device,
            json,
        } => {
            let module = LoadedSemanticModule::load(compiled_module)?;
            let registry = module_registry(models, &module.header().embedding_runtime, device)?;
            let report = semantix_eval::evaluate_module(&module, &registry);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("accuracy@1: {:.3}", report.metrics.accuracy_at_1);
                println!("recall@k: {:.3}", report.metrics.recall_at_k);
                println!("mrr: {:.3}", report.metrics.mean_reciprocal_rank);
                println!("failures: {}", report.failures.len());
                for failure in &report.failures {
                    println!("- {}: {}", failure.case_id, failure.message);
                }
            }
            if !report.failures.is_empty() {
                return Err("module evaluation regression".into());
            }
        }
        ModuleCommand::ExportPairs { path } => println!(
            "{}",
            serde_json::to_string_pretty(&export_pairs(&load_source(path)?))?
        ),
        ModuleCommand::ExportTriplets { path } => println!(
            "{}",
            serde_json::to_string_pretty(&export_triplets(&load_source(path)?))?
        ),
    }
    Ok(())
}

fn module_registry(
    package_path: PathBuf,
    runtime_name: &str,
    device: ExecutionDevice,
) -> Result<RuntimeRegistry, Box<dyn std::error::Error>> {
    // `--models` accepts either one model package or a directory containing a
    // package named after the semantic module's configured embedding runtime.
    let package_path = if ModelPackage::load(&package_path).is_ok() {
        package_path
    } else {
        package_path.join(runtime_name)
    };
    let package = ModelPackage::load(&package_path)?;
    let registration = package.registration();
    let fingerprint = format!(
        "{}:{}:{}",
        registration.descriptor.id,
        registration.descriptor.version,
        semantix_module::content_hash(&std::fs::read(&registration.descriptor.source.path)?)
    );
    let TextRuntime {
        runtime, model_id, ..
    } = text_runtime(package_path, device)?;
    let mut registry = RuntimeRegistry::new();
    registry.register(RegisteredEmbeddingRuntime {
        name: runtime_name.into(),
        runtime: Arc::new(runtime),
        model_id,
        model_fingerprint: fingerprint,
    })?;
    Ok(registry)
}

fn run_text(
    package_path: PathBuf,
    text: String,
    show: usize,
    device: ExecutionDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let TextRuntime {
        runtime, model_id, ..
    } = text_runtime(package_path, device)?;
    let result = runtime.execute(&model_id, RuntimeInput::Text(text))?;
    println!("model: {} {}", result.model_id, result.model_version);
    println!("backend: {}", result.backend);
    match result.value {
        SemanticValue::Embedding(embedding) => {
            println!("semantic output: embedding");
            println!("dimensions: {}", embedding.values.len());
            println!("normalized: true");
            println!(
                "values [first {}]: {:?}",
                show.min(embedding.values.len()),
                &embedding.values[..show.min(embedding.values.len())]
            );
        }
        SemanticValue::Tensor(tensor) => print_tensor_summary(&tensor, show),
        _ => return Err("the configured decoder returned an unsupported CLI result".into()),
    }
    Ok(())
}

fn compare_text(
    package_path: PathBuf,
    left: String,
    right: String,
    device: ExecutionDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let TextRuntime {
        runtime,
        model_id,
        backend,
        ..
    } = text_runtime(package_path, device)?;
    let left = execute_embedding(&runtime, &model_id, left)?;
    let right = execute_embedding(&runtime, &model_id, right)?;
    println!("model: {model_id}");
    println!("backend: {backend}");
    println!("embedding dimensions: {}", left.len());
    println!(
        "cosine similarity: {:.6}",
        cosine_similarity(&left, &right)?
    );
    Ok(())
}

fn rank_text(
    package_path: PathBuf,
    query: &str,
    candidates: &[String],
    device: ExecutionDevice,
    batch_size: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let TextRuntime {
        runtime,
        model_id,
        backend,
        fixed_batch_size,
    } = text_runtime(package_path, device)?;
    let mut embedder = RuntimeEmbedder::new(runtime, model_id, batch_size, fixed_batch_size)?;
    let ranked = rank_candidates(&mut embedder, query, candidates)?;
    println!("model: {}", embedder.model_id);
    println!("backend: {backend}");
    println!("batch size: {}", embedder.effective_batch_size());
    println!();
    for (index, candidate) in ranked.iter().enumerate() {
        println!("{}. {:.2}  {}", index + 1, candidate.score, candidate.text);
    }
    Ok(())
}

const BENCHMARK_QUERY: &str = "Cheese smells bad.";
const BENCHMARK_CANDIDATE: &str = "The cheese has an unpleasant odor.";

fn benchmark_text(
    package_path: PathBuf,
    iterations: usize,
    device: ExecutionDevice,
    batch_size: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if iterations == 0 {
        return Err("`--iterations` must be at least 1".into());
    }

    let load_started = Instant::now();
    let TextRuntime {
        runtime,
        model_id,
        backend,
        fixed_batch_size,
    } = text_runtime(package_path, device)?;
    let load_time = load_started.elapsed();

    let query_embedding = execute_embedding(&runtime, &model_id, BENCHMARK_QUERY)?;
    let candidate_embedding = execute_embedding(&runtime, &model_id, BENCHMARK_CANDIDATE)?;
    let embedding_timings = mean_timings(iterations, || {
        execute_embedding_profiled(&runtime, &model_id, BENCHMARK_QUERY).map(|(_, timings)| timings)
    })?;
    let compare_time = mean_duration(iterations, || {
        cosine_similarity(&query_embedding, &candidate_embedding)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;

    let candidates_100 = benchmark_candidates(100);
    let candidates_1_000 = benchmark_candidates(1_000);
    let mut embedder = RuntimeEmbedder::new(runtime, model_id, 1, fixed_batch_size)?;
    let rank_100_sequential_time = mean_duration(iterations, || {
        rank_candidates(&mut embedder, BENCHMARK_QUERY, &candidates_100)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;
    let rank_1_000_sequential_time = mean_duration(iterations, || {
        rank_candidates(&mut embedder, BENCHMARK_QUERY, &candidates_1_000)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;
    embedder.set_batch_size(batch_size)?;
    let effective_batch_size = embedder.effective_batch_size();
    let rank_100_batched_time = mean_duration(iterations, || {
        rank_candidates(&mut embedder, BENCHMARK_QUERY, &candidates_100)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;
    let rank_1_000_batched_time = mean_duration(iterations, || {
        rank_candidates(&mut embedder, BENCHMARK_QUERY, &candidates_1_000)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;

    println!("model: {}", embedder.model_id);
    println!("backend: {backend}");
    println!("iterations: {iterations}");
    println!("batched rank size: {effective_batch_size}");
    println!();
    println!("Model load: {}", format_duration(load_time));
    println!(
        "Tokenizer: {}",
        format_duration(embedding_timings.input_adaptation)
    );
    println!(
        "Inference: {}",
        format_duration(embedding_timings.model_execution)
    );
    println!(
        "Pooling + normalization: {}",
        format_duration(embedding_timings.output_decoding)
    );
    println!(
        "Embedding total: {}",
        format_duration(embedding_timings.total())
    );
    println!("Compare: {}", format_duration(compare_time));
    println!(
        "Rank 100 candidates (batch 1): {}",
        format_duration(rank_100_sequential_time)
    );
    println!(
        "Rank 100 candidates (batch {effective_batch_size}): {}",
        format_duration(rank_100_batched_time)
    );
    println!(
        "Rank 1,000 candidates (batch 1): {}",
        format_duration(rank_1_000_sequential_time)
    );
    println!(
        "Rank 1,000 candidates (batch {effective_batch_size}): {}",
        format_duration(rank_1_000_batched_time)
    );
    println!();
    println!("Model load includes package, tokenizer, graph inspection, and ORT session setup.");
    println!(
        "Embedding timing separates tokenizer adaptation, ONNX execution, and decoder pooling."
    );
    println!(
        "Compare measures cosine similarity only; warm operations are means of {iterations} run(s)."
    );
    Ok(())
}

fn benchmark_candidates(count: usize) -> Vec<String> {
    (0..count)
        .map(|index| match index % 4 {
            0 => format!("Candidate {index}: the cheese has an unpleasant odor."),
            1 => format!("Candidate {index}: Brad is not here."),
            2 => format!("Candidate {index}: the server restarted after maintenance."),
            _ => format!(
                "Candidate {index}: a detailed report describes an unrelated system event from yesterday."
            ),
        })
        .collect()
}

fn mean_duration<T>(
    iterations: usize,
    mut operation: impl FnMut() -> Result<T, Box<dyn std::error::Error>>,
) -> Result<Duration, Box<dyn std::error::Error>> {
    let divisor = timing_divisor(iterations)?;
    let started = Instant::now();
    for _ in 0..iterations {
        operation()?;
    }
    Ok(started.elapsed() / divisor)
}

fn mean_timings(
    iterations: usize,
    mut operation: impl FnMut() -> Result<ExecutionTimings, Box<dyn std::error::Error>>,
) -> Result<ExecutionTimings, Box<dyn std::error::Error>> {
    let divisor = timing_divisor(iterations)?;
    let mut input_adaptation = Duration::ZERO;
    let mut model_execution = Duration::ZERO;
    let mut output_decoding = Duration::ZERO;
    for _ in 0..iterations {
        let timings = operation()?;
        input_adaptation += timings.input_adaptation;
        model_execution += timings.model_execution;
        output_decoding += timings.output_decoding;
    }
    Ok(ExecutionTimings {
        input_adaptation: input_adaptation / divisor,
        model_execution: model_execution / divisor,
        output_decoding: output_decoding / divisor,
    })
}

fn timing_divisor(iterations: usize) -> Result<u32, Box<dyn std::error::Error>> {
    if iterations == 0 {
        return Err("`--iterations` must be at least 1".into());
    }
    u32::try_from(iterations).map_err(|_| "`--iterations` cannot exceed 4,294,967,295".into())
}

fn format_duration(duration: Duration) -> String {
    let milliseconds = duration.as_secs_f64() * 1_000.0;
    if milliseconds < 0.01 {
        format!("{:.2} µs", duration.as_secs_f64() * 1_000_000.0)
    } else {
        format!("{milliseconds:.2} ms")
    }
}

struct TextRuntime {
    runtime: SemanticRuntime,
    model_id: String,
    backend: String,
    fixed_batch_size: Option<usize>,
}

struct RuntimeEmbedder {
    runtime: SemanticRuntime,
    model_id: String,
    batch_size: usize,
    fixed_batch_size: Option<usize>,
}

impl RuntimeEmbedder {
    fn new(
        runtime: SemanticRuntime,
        model_id: String,
        batch_size: usize,
        fixed_batch_size: Option<usize>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if batch_size == 0 {
            return Err("`--batch-size` must be at least 1".into());
        }
        Ok(Self {
            runtime,
            model_id,
            batch_size,
            fixed_batch_size,
        })
    }

    fn set_batch_size(&mut self, batch_size: usize) -> Result<(), Box<dyn std::error::Error>> {
        if batch_size == 0 {
            return Err("`--batch-size` must be at least 1".into());
        }
        self.batch_size = batch_size;
        Ok(())
    }

    fn effective_batch_size(&self) -> usize {
        self.fixed_batch_size.unwrap_or(self.batch_size)
    }
}

impl Embedder for RuntimeEmbedder {
    fn embed(&mut self, text: &str) -> semantix_core::Result<Vec<f32>> {
        let SemanticResult { value, .. } = self
            .runtime
            .execute(&self.model_id, RuntimeInput::Text(text.into()))?;
        let SemanticValue::Embedding(embedding) = value else {
            return Err(semantix_core::SemanticError::InvalidInput(
                "`rank` requires the `embedding-mean-pool` decoder".into(),
            ));
        };
        Ok(embedding.values)
    }

    fn embed_batch(&mut self, texts: &[String]) -> semantix_core::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Err(semantix_core::SemanticError::InvalidInput(
                "text batch cannot be empty".into(),
            ));
        }
        let batch_size = self.effective_batch_size();
        let mut embeddings = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(batch_size) {
            let expected = chunk.len();
            let mut batch = chunk.to_vec();
            if let Some(fixed_batch_size) = self.fixed_batch_size
                && batch.len() < fixed_batch_size
            {
                let padding_text = batch.last().cloned().expect("non-empty candidate chunk");
                batch.resize(fixed_batch_size, padding_text);
            }
            let model_input_count = batch.len();
            let values = execute_embeddings(&self.runtime, &self.model_id, batch)
                .map_err(|error| semantix_core::SemanticError::InvalidInput(error.to_string()))?;
            if values.len() != model_input_count {
                return Err(semantix_core::SemanticError::InvalidInput(format!(
                    "batch execution returned {} embeddings for {} model inputs",
                    values.len(),
                    model_input_count
                )));
            }
            embeddings.extend(values.into_iter().take(expected));
        }
        Ok(embeddings)
    }
}

fn execute_embedding(
    runtime: &SemanticRuntime,
    model_id: &str,
    text: impl Into<String>,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let SemanticResult { value, .. } =
        runtime.execute(model_id, RuntimeInput::Text(text.into()))?;
    let SemanticValue::Embedding(embedding) = value else {
        return Err("`compare` requires the `embedding-mean-pool` decoder".into());
    };
    Ok(embedding.values)
}

fn execute_embedding_profiled(
    runtime: &SemanticRuntime,
    model_id: &str,
    text: impl Into<String>,
) -> Result<(Vec<f32>, ExecutionTimings), Box<dyn std::error::Error>> {
    let ProfiledSemanticResult {
        result: SemanticResult { value, .. },
        timings,
    } = runtime.execute_profiled(model_id, RuntimeInput::Text(text.into()))?;
    let SemanticValue::Embedding(embedding) = value else {
        return Err("`benchmark` requires the `embedding-mean-pool` decoder".into());
    };
    Ok((embedding.values, timings))
}

fn execute_embeddings(
    runtime: &SemanticRuntime,
    model_id: &str,
    texts: Vec<String>,
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let SemanticResult { value, .. } = runtime.execute(model_id, RuntimeInput::TextBatch(texts))?;
    embedding_values(value)
}

fn embedding_values(value: SemanticValue) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    match value {
        SemanticValue::Embedding(embedding) => Ok(vec![embedding.values]),
        SemanticValue::Embeddings(embeddings) => Ok(embeddings.values),
        _ => Err("`rank` requires the `embedding-mean-pool` decoder".into()),
    }
}

fn text_runtime(
    package_path: PathBuf,
    device: ExecutionDevice,
) -> Result<TextRuntime, Box<dyn std::error::Error>> {
    let executor = executor_for(device)?;
    let backend = executor.backend_name().to_owned();
    let package = ModelPackage::load(package_path)?;
    let registration = package.registration().clone();
    let model_id = registration.descriptor.id.clone();
    let decoder_name = registration.decoder.clone();
    let output = registration
        .descriptor
        .outputs
        .first()
        .ok_or("model package must declare at least one output")?
        .name
        .clone();
    let sequence_length = fixed_sequence_length(&registration)?;
    let input_contract = inspect_model(&registration.descriptor.source.path)?;
    let (input_ids_type, attention_mask_type, token_type_ids_name) =
        input_tensor_types(&input_contract.inputs)?;
    let fixed_batch_size = fixed_input_batch_size(&input_contract.inputs)?;
    let tokenizer_path = package.root().join("tokenizer.json");
    let tokenizer = match sequence_length {
        Some(sequence_length) => {
            HfTokenizerAdapter::from_file_with_fixed_length(tokenizer_path, sequence_length)?
        }
        None => HfTokenizerAdapter::from_file(tokenizer_path)?,
    }
    .with_tensor_names("input_ids", "attention_mask", token_type_ids_name)
    .with_tensor_types(input_ids_type, attention_mask_type);
    let decoder: Arc<dyn OutputDecoder> = match decoder_name.as_str() {
        "tensor" => Arc::new(TensorDecoder::new(output)),
        "embedding-mean-pool" => {
            Arc::new(MeanPoolingEmbeddingDecoder::new(output, "attention_mask"))
        }
        unsupported => return Err(format!("unsupported CLI decoder `{unsupported}`").into()),
    };
    let runtime = SemanticRuntime::builder(executor)
        .register_adapter("hf-tokenizer", Arc::new(tokenizer))?
        .register_decoder(decoder_name, decoder)?
        .register_model(registration)?
        .build()?;
    Ok(TextRuntime {
        runtime,
        model_id,
        backend,
        fixed_batch_size,
    })
}

#[allow(clippy::unnecessary_wraps)] // The non-CUDA build rejects CUDA before model loading.
fn executor_for(
    device: ExecutionDevice,
) -> Result<Arc<dyn ModelExecutor>, Box<dyn std::error::Error>> {
    match device {
        ExecutionDevice::Cpu => Ok(Arc::new(OrtExecutor::new())),
        ExecutionDevice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Ok(Arc::new(semantix_ort::CudaOrtExecutor::new(0)))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("CUDA support is not compiled in; rebuild with `--features cuda` and run with `--device cuda`".into())
            }
        }
    }
}

fn input_tensor_types(
    inputs: &[OrtTensorInfo],
) -> Result<(TokenTensorType, TokenTensorType, Option<String>), Box<dyn std::error::Error>> {
    let ids = inputs
        .iter()
        .find(|input| input.name == "input_ids")
        .ok_or("ONNX graph has no `input_ids` input")?;
    let mask = inputs
        .iter()
        .find(|input| input.name == "attention_mask")
        .ok_or("ONNX graph has no `attention_mask` input")?;
    let input_ids_type = ort_token_type(ids)?;
    let token_type_ids_name = match inputs.iter().find(|input| input.name == "token_type_ids") {
        Some(token_type_ids) if ort_token_type(token_type_ids)? != input_ids_type => {
            return Err("`token_type_ids` must have the same numeric type as `input_ids`".into());
        }
        Some(token_type_ids) => Some(token_type_ids.name.clone()),
        None => None,
    };
    Ok((input_ids_type, ort_token_type(mask)?, token_type_ids_name))
}

fn fixed_input_batch_size(
    inputs: &[OrtTensorInfo],
) -> Result<Option<usize>, Box<dyn std::error::Error>> {
    let mut dimensions = Vec::new();
    for name in ["input_ids", "attention_mask", "token_type_ids"] {
        let Some(input) = inputs.iter().find(|input| input.name == name) else {
            continue;
        };
        dimensions.push(
            input
                .shape
                .first()
                .copied()
                .ok_or_else(|| format!("ONNX input `{name}` has no batch dimension"))?,
        );
    }
    let Some(first) = dimensions.first().copied() else {
        return Err("ONNX graph has no transformer text inputs".into());
    };
    if dimensions.iter().any(|dimension| *dimension != first) {
        return Err("transformer inputs must declare matching batch dimensions".into());
    }
    Ok(first)
}

fn ort_token_type(input: &OrtTensorInfo) -> Result<TokenTensorType, Box<dyn std::error::Error>> {
    match input.element_type.as_str() {
        "Int64" => Ok(TokenTensorType::I64),
        "Float32" => Ok(TokenTensorType::F32),
        unexpected => Err(format!(
            "unsupported tensor type `{unexpected}` for `{}`",
            input.name
        )
        .into()),
    }
}

fn fixed_sequence_length(
    registration: &semantix_core::ModelRegistration,
) -> Result<Option<usize>, Box<dyn std::error::Error>> {
    let input = registration
        .descriptor
        .inputs
        .iter()
        .find(|input| input.name == "input_ids")
        .ok_or("model package must declare an `input_ids` input")?;
    Ok(input.shape.get(1).and_then(|dimension| *dimension))
}

fn print_tensor_summary(tensor: &Tensor, show: usize) {
    println!("output shape: {:?}", tensor.shape);
    match &tensor.data {
        TensorData::F32(values) => println!(
            "f32 values [first {}]: {:?}",
            show.min(values.len()),
            &values[..show.min(values.len())]
        ),
        TensorData::I64(values) => println!(
            "i64 values [first {}]: {:?}",
            show.min(values.len()),
            &values[..show.min(values.len())]
        ),
        TensorData::U8(values) => println!(
            "u8 values [first {}]: {:?}",
            show.min(values.len()),
            &values[..show.min(values.len())]
        ),
        TensorData::Bool(values) => println!(
            "bool values [first {}]: {:?}",
            show.min(values.len()),
            &values[..show.min(values.len())]
        ),
    }
}
