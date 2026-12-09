# Semantix v0 Architecture Brief

## Objective

Build a generic, standalone semantic inference runtime for executing portable machine-learning models and exposing their outputs through stable, typed contracts.

Semantix is not a reasoning system, an LLM framework, or an application-specific domain layer. Its responsibility is to convert external inputs into model tensors, execute models through pluggable backends, decode model outputs, and return normalized semantic values.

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

It deliberately excludes:

- reasoning state or persistent memory
- domain-specific entities or application intents
- LLM or remote API dependencies
- application authorization or state mutation logic

## Workspace Layout

```text
semantix/
├── Cargo.toml
├── README.md
├── LICENSE-MIT
├── LICENSE-APACHE
├── crates/
│   ├── semantix/          # public facade, feature flags, and PackageEmbedder
│   ├── semantix-core/     # runtime-neutral contracts and tensor types
│   ├── semantix-ort/      # ONNX Runtime backend using ort
│   ├── semantix-adapters/ # input preprocessing and Hugging Face tokenizers
│   ├── semantix-decoders/ # reusable output decoding and pooling strategies
│   ├── semantix-package/  # declarative model manifests, validation, and loading
│   ├── semantix-module/   # compiled semantic modules and deterministic ranking
│   ├── semantix-eval/     # conformance testing and retrieval evaluation
│   └── semantix-cli/      # command-line model execution and inspection
├── scripts/
└── docs/
```

## Core Abstractions

`semantix-core` defines backend-independent contracts:

```rust
pub trait InputAdapter: Send + Sync {
    fn adapt(
        &self,
        input: &RuntimeInput,
        model: &ModelDescriptor,
    ) -> Result<TensorMap>;
}

pub trait ModelExecutor: Send + Sync {
    fn backend_name(&self) -> &str;
    fn load(&self, descriptor: &ModelDescriptor) -> Result<Box<dyn LoadedModel>>;
}

pub trait LoadedModel: Send + Sync {
    fn execute(&self, inputs: &TensorMap) -> Result<TensorMap>;
}

pub trait OutputDecoder: Send + Sync {
    fn decode(
        &self,
        outputs: &TensorMap,
        context: &DecodeContext<'_>,
    ) -> Result<SemanticValue>;
}
```

Applications consume Semantix either through the lower-level `SemanticRuntime::builder(...)` pipeline or, for local Hugging Face + ONNX text-embedding packages, directly via `semantix::PackageEmbedder`:

```rust
use std::sync::Arc;
use semantix::{PackageEmbedder, ort::OrtExecutor};

let executor = Arc::new(OrtExecutor::new().with_intra_threads(2));
let embedder = PackageEmbedder::load_with_executor("./models/all-minilm-l6-v2", executor, 32)?;
let vector = embedder.embed_text("Example input")?;
```
