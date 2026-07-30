Recommended structure:

```text
semantix/
├── crates/
│   ├── semantix-core
│   ├── semantix-ort
│   ├── semantix-adapters
│   ├── semantix-decoders
│   ├── semantix-models
│   ├── semantix-eval
│   └── semantix-cli
```

The project identity would be:

```text
Semantix
A generic semantic inference runtime for portable model execution.
```

## Scope

Semantix should be completely independent of RXN and Prometheus.

It should provide:

```text
input
  ↓
adapter
  ↓
named tensors
  ↓
model executor
  ↓
named tensors
  ↓
decoder
  ↓
typed semantic output
```

It should not contain:

- RXN types
- Prometheus concepts
- reasoning state
- persistent memory
- domain-specific entities
- application intents
- LLM dependencies
- application authorization
- state mutation logic

RXN would later consume it like any other Rust dependency:

```toml
[dependencies]
semantix-core = { path = "../semantix/crates/semantix-core" }
semantix-ort = { path = "../semantix/crates/semantix-ort" }
```

Or through a single facade crate:

```toml
[dependencies]
semantix = "0.1"
```

## Recommended crate layout

```text
semantix/
├── Cargo.toml
├── README.md
├── LICENSE
├── crates/
│   ├── semantix/
│   │   └── public facade and common feature flags
│   │
│   ├── semantix-core/
│   │   └── runtime-neutral contracts and data types
│   │
│   ├── semantix-ort/
│   │   └── ONNX Runtime backend using ort
│   │
│   ├── semantix-adapters/
│   │   └── input preprocessing and tensor construction
│   │
│   ├── semantix-decoders/
│   │   └── reusable output decoding strategies
│   │
│   ├── semantix-package/
│   │   └── model manifests, assets, validation, and loading
│   │
│   ├── semantix-eval/
│   │   └── conformance testing and model evaluation
│   │
│   └── semantix-cli/
│       └── command-line model execution and inspection
│
├── examples/
│   ├── text-classification/
│   ├── embeddings/
│   ├── token-classification/
│   └── numeric-regression/
│
├── test-models/
└── docs/
```

## Core abstractions

`semantix-core` should define only stable, backend-independent contracts:

```rust
pub trait InputAdapter: Send + Sync {
    fn adapt(
        &self,
        input: &RuntimeInput,
        model: &ModelDescriptor,
    ) -> Result<TensorMap, SemanticError>;
}
```

```rust
pub trait ModelExecutor: Send + Sync {
    fn load(
        &self,
        descriptor: &ModelDescriptor,
    ) -> Result<Box<dyn LoadedModel>, SemanticError>;
}
```

```rust
pub trait LoadedModel: Send + Sync {
    fn execute(
        &self,
        inputs: &TensorMap,
    ) -> Result<TensorMap, SemanticError>;
}
```

```rust
pub trait OutputDecoder: Send + Sync {
    fn decode(
        &self,
        outputs: &TensorMap,
        context: &DecodeContext,
    ) -> Result<SemanticValue, SemanticError>;
}
```

```rust
pub struct SemanticRuntime {
    registry: PluginRegistry,
    models: ModelRegistry,
    executor: Arc<dyn ModelExecutor>,
}
```

The public result should remain generic:

```rust
pub enum SemanticValue {
    Classification(ClassificationResult),
    MultiLabel(MultiLabelResult),
    TokenLabels(TokenLabelResult),
    Embedding(EmbeddingResult),
    Ranking(RankingResult),
    Regression(RegressionResult),
    Record(StructuredRecord),
    Tensor(TensorValue),
}
```

## Repository objective

# Semantix

## Objective

Build a generic, standalone semantic inference runtime for executing portable machine-learning models and exposing their outputs through stable, typed contracts.

Semantix is not a reasoning system.

Semantix is not an LLM framework.

Semantix is not tied to a domain, application, or model architecture.

Its responsibility is to convert external inputs into model tensors, execute models through pluggable backends, decode model outputs, and return normalized semantic values.

## Primary Research Question

Can heterogeneous semantic models be executed through one extensible runtime without coupling applications to model-specific preprocessing, tensor layouts, execution libraries, or output formats?

## Core Pipeline

```text
RuntimeInput
    ↓
InputAdapter
    ↓
TensorMap
    ↓
ModelExecutor
    ↓
TensorMap
    ↓
OutputDecoder
    ↓
SemanticValue
```

## Design Requirements

Semantix must:

- operate as an independent Rust workspace
- expose backend-independent public types
- support ONNX Runtime through the `ort` crate
- allow additional execution backends later
- support configurable input adapters
- support configurable output decoders
- load models from declarative manifests
- support unrelated model types
- operate without an LLM
- operate without a network connection
- expose model identity and execution provenance
- provide deterministic conformance tests
- support CPU execution
- optionally support CUDA execution
- avoid application-specific concepts in core crates

## Initial Model Classes

The first release should support:

- single-label classification
- multi-label classification
- token classification
- embeddings
- regression
- ranking
- raw tensor passthrough

## Initial Input Adapters

The first release should support:

- raw tensors
- numeric vectors
- JSON field mapping
- Hugging Face tokenizers
- pre-tokenized input

Image and audio adapters can follow after the core contracts stabilize.

## Initial Execution Backend

The first backend is ONNX Runtime through the Rust `ort` crate.

The backend must remain isolated inside `semantix-ort`.

No ORT type may appear in public `semantix-core` interfaces.

## Integration Model

Applications consume Semantix as a library:

```rust
let runtime = SemanticRuntime::builder()
    .with_executor(OrtExecutor::new()?)
    .register_adapter("hf-tokenizer", tokenizer_adapter)
    .register_decoder("classification", classification_decoder)
    .load_package("./models/topic-classifier")?
    .build()?;

let result = runtime.execute(
    "topic-classifier",
    RuntimeInput::Text("Example input".into()),
)?;
```

The application decides what the semantic result means and how it should be used.

Semantix performs no reasoning, authorization, state mutation, planning, or response generation.

## Alternative names

If `Semantix` is unavailable or feels too close to existing projects:

| Name | Character |
|---|---|
| **Semantix** | Best overall, direct and reusable |
| **Sema** | Minimal, but more likely to collide |
| **Noema** | Distinctive, derived from a unit of meaning |
| **Semafor** | Suggests semantic routing, but commonly used elsewhere |
| **Lexon** | Good for language-oriented processing, less suitable for non-text models |
| **Nodus** | Suggests connection and structure, but not explicitly semantic |
| **MeaningKit** | Clear, but less suitable as a low-level Rust runtime |
| **Semantic Runtime** | Accurate, but weak as a unique project identity |

My recommendation remains:

```text
Repository: semantix
Facade crate: semantix
Core crate: semantix-core
ORT backend: semantix-ort