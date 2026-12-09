//! Command-line entry point for Semantix.

use std::{
    path::PathBuf,
    process::ExitCode,
    sync::Arc,
    time::{Duration, Instant},
};

use clap::{Parser, Subcommand, ValueEnum};
use semantix::{PackageEmbedder, TextPackageRuntime};
use semantix_core::{
    ExecutionTimings, ModelExecutor, RuntimeInput, SemanticValue, Tensor, TensorData,
};
use semantix_decoders::{cosine_similarity, rank_candidates};
use semantix_module::{
    CollectionId, LoadedSemanticModule, RegisteredEmbeddingRuntime, RuntimeRegistry,
    SemanticModuleCompiler, SemanticRankRequest, artifact_hash, export_pairs, export_triplets,
    load_source, read_compiled, validate_source, write_compiled,
};
use semantix_ort::{OrtExecutor, inspect_model};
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
        } => compare_text(package, &left, &right, device)?,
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
    let text_pkg = TextPackageRuntime::load_with_executor(package_path, executor_for(device)?)?;
    let model_id = text_pkg.model_id().to_owned();
    let mut registry = RuntimeRegistry::new();
    registry.register(RegisteredEmbeddingRuntime {
        name: runtime_name.into(),
        runtime: Arc::new(text_pkg.into_runtime()),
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
    let text_pkg = TextPackageRuntime::load_with_executor(package_path, executor_for(device)?)?;
    let result = text_pkg
        .runtime()
        .execute(text_pkg.model_id(), RuntimeInput::Text(text))?;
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
    left: &str,
    right: &str,
    device: ExecutionDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let embedder = PackageEmbedder::load_with_executor(package_path, executor_for(device)?, 1)?;
    let left = embedder.embed_text(left)?;
    let right = embedder.embed_text(right)?;
    println!("model: {}", embedder.model_id());
    println!("backend: {}", embedder.backend());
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
    let mut embedder =
        PackageEmbedder::load_with_executor(package_path, executor_for(device)?, batch_size)?;
    let ranked = rank_candidates(&mut embedder, query, candidates)?;
    println!("model: {}", embedder.model_id());
    println!("backend: {}", embedder.backend());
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
    let mut embedder = PackageEmbedder::load_with_executor(package_path, executor_for(device)?, 1)?;
    let load_time = load_started.elapsed();

    let query_embedding = embedder.embed_text(BENCHMARK_QUERY)?;
    let candidate_embedding = embedder.embed_text(BENCHMARK_CANDIDATE)?;
    let embedding_timings = mean_timings(iterations, || {
        embedder
            .embed_text_profiled(BENCHMARK_QUERY)
            .map(|(_, timings)| timings)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;
    let compare_time = mean_duration(iterations, || {
        cosine_similarity(&query_embedding, &candidate_embedding)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;

    let candidates_100 = benchmark_candidates(100);
    let candidates_1_000 = benchmark_candidates(1_000);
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

    println!("model: {}", embedder.model_id());
    println!("backend: {}", embedder.backend());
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
