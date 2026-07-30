//! Command-line entry point for Semantix.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use clap::{Parser, Subcommand, ValueEnum};
use semantix_adapters::{HfTokenizerAdapter, TokenTensorType};
use semantix_core::{
    ModelExecutor, OutputDecoder, RuntimeInput, SemanticResult, SemanticRuntime, SemanticValue,
    Tensor, TensorData,
};
use semantix_decoders::{
    Embedder, MeanPoolingEmbeddingDecoder, TensorDecoder, cosine_similarity, rank_candidates,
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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ExecutionDevice {
    /// Use ONNX Runtime's CPU execution provider.
    Cpu,
    /// Use the CUDA execution provider on device zero.
    Cuda,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Cli::parse().command {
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
        } => rank_text(package, &query, &candidates, device)?,
        Command::Benchmark {
            package,
            iterations,
            device,
        } => benchmark_text(package, iterations, device)?,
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

fn run_text(
    package_path: PathBuf,
    text: String,
    show: usize,
    device: ExecutionDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let (runtime, model_id, _) = text_runtime(package_path, device)?;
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
    let (runtime, model_id, backend) = text_runtime(package_path, device)?;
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
) -> Result<(), Box<dyn std::error::Error>> {
    let (runtime, model_id, backend) = text_runtime(package_path, device)?;
    let mut embedder = RuntimeEmbedder { runtime, model_id };
    let ranked = rank_candidates(&mut embedder, query, candidates)?;
    println!("model: {}", embedder.model_id);
    println!("backend: {backend}");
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
) -> Result<(), Box<dyn std::error::Error>> {
    if iterations == 0 {
        return Err("`--iterations` must be at least 1".into());
    }

    let load_started = Instant::now();
    let (runtime, model_id, backend) = text_runtime(package_path, device)?;
    let load_time = load_started.elapsed();

    let query_embedding = execute_embedding(&runtime, &model_id, BENCHMARK_QUERY)?;
    let candidate_embedding = execute_embedding(&runtime, &model_id, BENCHMARK_CANDIDATE)?;
    let embedding_time = mean_duration(iterations, || {
        execute_embedding(&runtime, &model_id, BENCHMARK_QUERY)
    })?;
    let compare_time = mean_duration(iterations, || {
        cosine_similarity(&query_embedding, &candidate_embedding)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;

    let candidates_100 = benchmark_candidates(100);
    let candidates_1_000 = benchmark_candidates(1_000);
    let mut embedder = RuntimeEmbedder { runtime, model_id };
    let rank_100_time = mean_duration(iterations, || {
        rank_candidates(&mut embedder, BENCHMARK_QUERY, &candidates_100)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;
    let rank_1_000_time = mean_duration(iterations, || {
        rank_candidates(&mut embedder, BENCHMARK_QUERY, &candidates_1_000)
            .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)
    })?;

    println!("model: {}", embedder.model_id);
    println!("backend: {backend}");
    println!("iterations: {iterations}");
    println!();
    println!("Model load: {}", format_duration(load_time));
    println!("Embedding: {}", format_duration(embedding_time));
    println!("Compare: {}", format_duration(compare_time));
    println!("Rank 100 candidates: {}", format_duration(rank_100_time));
    println!(
        "Rank 1,000 candidates: {}",
        format_duration(rank_1_000_time)
    );
    println!();
    println!("Model load includes package, tokenizer, graph inspection, and ORT session setup.");
    println!(
        "Embedding and ranking include tokenization, ONNX execution, pooling, and normalization."
    );
    println!(
        "Compare measures cosine similarity only; warm operations are means of {iterations} run(s)."
    );
    Ok(())
}

fn benchmark_candidates(count: usize) -> Vec<String> {
    (0..count)
        .map(|index| format!("Candidate {index}: the cheese has an unpleasant odor."))
        .collect()
}

fn mean_duration<T>(
    iterations: usize,
    mut operation: impl FnMut() -> Result<T, Box<dyn std::error::Error>>,
) -> Result<Duration, Box<dyn std::error::Error>> {
    let divisor =
        u32::try_from(iterations).map_err(|_| "`--iterations` cannot exceed 4,294,967,295")?;
    let started = Instant::now();
    for _ in 0..iterations {
        operation()?;
    }
    Ok(started.elapsed() / divisor)
}

fn format_duration(duration: Duration) -> String {
    let milliseconds = duration.as_secs_f64() * 1_000.0;
    if milliseconds < 0.01 {
        format!("{:.2} µs", duration.as_secs_f64() * 1_000_000.0)
    } else {
        format!("{milliseconds:.2} ms")
    }
}

struct RuntimeEmbedder {
    runtime: SemanticRuntime,
    model_id: String,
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

fn text_runtime(
    package_path: PathBuf,
    device: ExecutionDevice,
) -> Result<(SemanticRuntime, String, String), Box<dyn std::error::Error>> {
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
    Ok((runtime, model_id, backend))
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
