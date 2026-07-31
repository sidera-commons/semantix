# Semantix Semantic Modules v1

## Objective

Add a generic semantic-module layer above Semantix’s existing inference pipeline.

A semantic module packages opaque semantic items with descriptions, examples, contrasts, metadata, ranking configuration, and evaluation cases. Semantix compiles those texts into embeddings and ranks items against a query.

Semantix must not interpret what an item means.

```text
Application-defined meanings
        │
        ▼
Semantic module source
        │
        ▼
Semantix module compiler
        │
        ├── adapter
        ├── executor
        └── embedding decoder
        │
        ▼
Compiled semantic module
        │
        ▼
Query text
        │
        ▼
Semantix embedding pipeline
        │
        ▼
Document similarity
        │
        ▼
Item score aggregation
        │
        ▼
Ranked opaque item IDs
```

Examples of valid item IDs:

```text
reminder.create
tool.github.search
document.invoice
intent.request_information
product.database
```

Semantix treats all of them as opaque strings.

---

# Architectural boundaries

## Semantix owns

- Semantic-module manifest validation
- Semantic document construction
- Module compilation
- Embedding generation through registered Semantix models
- Precomputed embedding storage
- Query embedding
- Similarity calculation
- Per-item score aggregation
- Ranked result evidence
- Evaluation metrics
- Pair and triplet export
- Deterministic compiled-module loading

## Applications own

- Capabilities
- Entities
- Operations
- Intent semantics
- Role schemas
- Execution behavior
- Routing
- Policy
- State mutation
- Domain rules
- Module activation and storage policy

## Semantix must not add

```rust
enum Operation { ... }
enum Intent { ... }
struct Capability { ... }
struct EntitySchema { ... }
```

Application-specific metadata must remain opaque:

```rust
pub type SemanticMetadata =
    serde_json::Map<String, serde_json::Value>;
```

---

# Existing inference architecture remains unchanged

Semantic modules must use the existing pipeline:

```text
application input
  → adapter
  → named tensors
  → executor
  → output tensors
  → decoder
  → typed semantic result
```

At compilation time:

```text
semantic document text
  → configured text adapter
  → registered executor
  → embedding decoder
  → normalized document embedding
```

At query time:

```text
query text
  → same adapter
  → same executor
  → same embedding decoder
  → normalized query embedding
```

The module layer must not call ONNX Runtime directly.

---

# Crate changes

## Add `semantix-module`

This should be the only new crate required for the initial implementation.

```text
semantix-module/
├── src/
│   ├── lib.rs
│   ├── manifest.rs
│   ├── source.rs
│   ├── validation.rs
│   ├── document.rs
│   ├── compiler.rs
│   ├── compiled.rs
│   ├── loader.rs
│   ├── ranking.rs
│   ├── aggregation.rs
│   ├── evidence.rs
│   ├── trace.rs
│   └── error.rs
└── tests/
    ├── manifest_validation.rs
    ├── document_generation.rs
    ├── compilation.rs
    ├── ranking.rs
    ├── aggregation.rs
    ├── determinism.rs
    └── compatibility.rs
```

Responsibilities:

- Load semantic-module source manifests
- Validate module contents
- Generate semantic documents
- Invoke named Semantix embedding runtimes
- Produce compiled semantic modules
- Load compiled modules
- Rank queries against module collections
- Return item IDs, scores, metadata, and evidence

## Extend `semantix-eval`

Add module-level retrieval evaluation.

```text
semantix-eval/
└── src/
    ├── module_cases.rs
    ├── module_runner.rs
    ├── retrieval_metrics.rs
    └── module_report.rs
```

Keep the current model conformance functionality unchanged.

## Extend `semantix-cli`

Add:

```text
semantix module validate <path>
semantix module compile <path> --output <path>
semantix module inspect <compiled-module>
semantix module rank <compiled-module> "<query>"
semantix module evaluate <compiled-module>
semantix module export-pairs <path>
semantix module export-triplets <path>
```

## Extend the `semantix` facade

Add an optional feature:

```toml
[features]
module = ["dep:semantix-module"]
```

Re-export `semantix-module` when enabled.

## Leave these crates structurally unchanged

- `semantix-core`
- `semantix-adapters`
- `semantix-decoders`
- `semantix-ort`
- `semantix-package`

Small API additions are acceptable when needed, but semantic-module concepts should not move into `semantix-core`.

`semantix-package` must remain the loader for model packages. A semantic module is not a model package.

---

# Source module format

Use TOML to match the current model-package ecosystem.

```text
reminders/
├── semantic.toml
└── evaluations.toml
```

A single-file module should also be supported.

## Example `semantic.toml`

```toml
[semantic_module]
id = "example.reminders"
version = "1.0.0"
format_version = 1

[embedding]
runtime = "sentence-encoder"
expected_dimensions = 384

[ranking]
document_limit = 32
item_limit = 8
aggregation = "weighted-max"
minimum_score = 0.55
minimum_margin = 0.04

[ranking.weights]
description = 1.0
example = 0.9

[[collections]]
id = "reminder-actions"

[[collections.items]]
id = "reminder.create"
description = """
Create a new reminder for an action at a specified time or recurring
schedule.
"""
examples = [
    "Remind me to call Sam tomorrow.",
    "Set a reminder to take my medication on Thursday.",
    "Alert me every weekday at nine."
]
contrasts = [
    "Change the time of an existing reminder.",
    "Cancel an existing reminder.",
    "Ask when an existing reminder occurs."
]

[collections.items.metadata]
application_kind = "operation"
application_ref = "reminder.create"

[[collections.items]]
id = "reminder.update"
description = """
Change the time, recurrence, subject, or other details of an existing
reminder.
"""
examples = [
    "Move my reminder to Friday.",
    "Change it from eight to nine.",
    "Update the reminder so it repeats weekly."
]
contrasts = [
    "Create a new reminder.",
    "Cancel an existing reminder."
]

[collections.items.metadata]
application_kind = "operation"
application_ref = "reminder.update"
```

Semantix validates and preserves `metadata`, but never reads its fields.

---

# Core module types

```rust
pub struct SemanticModuleSource {
    pub manifest: SemanticModuleManifest,
    pub collections: Vec<SemanticCollection>,
    pub evaluations: Vec<SemanticEvaluationCase>,
}

pub struct SemanticModuleManifest {
    pub id: ModuleId,
    pub version: ModuleVersion,
    pub format_version: u32,
    pub embedding: EmbeddingBinding,
    pub ranking: RankingConfiguration,
}

pub struct EmbeddingBinding {
    pub runtime: String,
    pub expected_dimensions: Option<usize>,
}

pub struct SemanticCollection {
    pub id: CollectionId,
    pub items: Vec<SemanticItem>,
}

pub struct SemanticItem {
    pub id: ItemId,
    pub description: String,
    pub examples: Vec<String>,
    pub contrasts: Vec<String>,
    pub metadata: SemanticMetadata,
}
```

Identifiers should be strongly typed wrappers:

```rust
pub struct ModuleId(String);
pub struct CollectionId(String);
pub struct ItemId(String);
```

Do not interpret identifier naming conventions.

---

# Semantic document generation

Compile each item into separate semantic documents.

```rust
pub enum SemanticSourceKind {
    Description,
    PositiveExample,
}
```

Example:

```text
Item: reminder.create

Document 1:
    kind = Description
    text = "Create a new reminder..."

Document 2:
    kind = PositiveExample
    source_index = 0
    text = "Remind me to call Sam tomorrow."

Document 3:
    kind = PositiveExample
    source_index = 1
    text = "Set a reminder..."
```

Each generated document must retain:

```rust
pub struct SemanticDocument {
    pub module_id: ModuleId,
    pub module_version: ModuleVersion,
    pub collection_id: CollectionId,
    pub item_id: ItemId,
    pub source_kind: SemanticSourceKind,
    pub source_index: Option<usize>,
    pub source_hash: ContentHash,
    pub text: String,
}
```

Contrasts must not enter the positive document pool in v1. They are used for:

- Evaluation
- Pair export
- Triplet export
- Future reranker training

---

# Compiled semantic module

The compiler produces a self-contained, versioned artifact.

```rust
pub struct CompiledSemanticModule {
    pub header: CompiledModuleHeader,
    pub collections: Vec<CompiledCollection>,
    pub documents: Vec<CompiledSemanticDocument>,
    pub evaluations: Vec<SemanticEvaluationCase>,
}
```

```rust
pub struct CompiledModuleHeader {
    pub format_version: u32,
    pub module_id: ModuleId,
    pub module_version: ModuleVersion,
    pub source_hash: ContentHash,
    pub embedding_runtime: String,
    pub embedding_model_fingerprint: String,
    pub embedding_dimensions: usize,
    pub ranking: RankingConfiguration,
}
```

Each compiled document contains:

```rust
pub struct CompiledSemanticDocument {
    pub identity: SemanticDocumentIdentity,
    pub source_hash: ContentHash,
    pub embedding: Vec<f32>,
}
```

The compiled artifact should also preserve item metadata and source-document identity.

It does not need to preserve raw source text unless configured to do so.

## Serialization

Use a deterministic binary encoding already accepted by the project, or add one with these requirements:

- Explicit magic header
- Explicit format version
- Stable field order
- Length checks
- Content hash
- No executable content
- Bounded allocations during load

Do not use Rust-native memory layout or unversioned `bincode` defaults as the persistent contract.

A provisional file extension such as `.semx` is acceptable, but the format version matters more than the extension.

---

# Compiler API

```rust
pub struct SemanticModuleCompiler<'a> {
    registry: &'a RuntimeRegistry,
}

impl SemanticModuleCompiler<'_> {
    pub fn compile(
        &self,
        source: SemanticModuleSource,
    ) -> Result<CompiledSemanticModule, ModuleCompileError>;
}
```

Compilation flow:

```text
Load source
    ↓
Validate manifest
    ↓
Validate collections and items
    ↓
Generate semantic documents
    ↓
Resolve named embedding runtime
    ↓
Embed documents in batches
    ↓
Validate output dimensions
    ↓
Validate finite normalized vectors
    ↓
Construct compiled module
    ↓
Compute source and artifact hashes
    ↓
Serialize atomically
```

The compiler should use the existing runtime registry and typed embedding output.

It must fail when:

- The named runtime is missing
- The runtime does not return embeddings
- Embedding dimensions differ
- Embeddings contain NaN or infinity
- Item IDs are duplicated within a collection
- Collections are empty
- An item has neither description nor examples
- Ranking configuration is invalid

---

# Loaded module API

```rust
pub struct LoadedSemanticModule {
    header: CompiledModuleHeader,
    collections: BTreeMap<CollectionId, LoadedCollection>,
}
```

```rust
pub struct SemanticRankRequest<'a> {
    pub collection: &'a CollectionId,
    pub query: &'a str,
    pub limit: Option<usize>,
}

pub struct SemanticRankResult {
    pub items: Vec<RankedSemanticItem>,
    pub completion: SemanticRankCompletion,
    pub trace: SemanticRankTrace,
}

pub struct RankedSemanticItem {
    pub item_id: ItemId,
    pub score: f32,
    pub metadata: SemanticMetadata,
    pub evidence: Vec<SemanticMatchEvidence>,
}
```

Completion status:

```rust
pub enum SemanticRankCompletion {
    Ranked,
    AbstainedBelowThreshold,
    AbstainedInsufficientMargin,
    NoCandidates,
}
```

---

# Query execution

```text
Query text
    ↓
Resolve compiled module's embedding runtime
    ↓
Run existing Semantix pipeline
    ↓
Receive normalized query embedding
    ↓
Compare against document embeddings
    ↓
Retain top document matches
    ↓
Aggregate by item
    ↓
Apply score and margin thresholds
    ↓
Return ranked opaque item IDs
```

A compiled module must record the embedding model fingerprint.

At query time, reject incompatible runtimes rather than silently embedding with another model.

---

# Document similarity

For normalized vectors:

```text
score = dot(query_embedding, document_embedding)
```

Still validate that both vectors have equal dimensions and finite values.

The existing cosine implementation should be reused where possible.

---

# Item aggregation

Support three generic methods in v1:

```rust
pub enum AggregationMethod {
    Maximum,
    MeanTopK { k: usize },
    WeightedMaximum,
}
```

## Maximum

```text
item score = maximum document score for the item
```

## Mean top-k

```text
item score = mean of the item's highest k document scores
```

## Weighted maximum

```text
item score =
    maximum(
        document score × configured source-kind weight
    )
```

Configuration:

```toml
[ranking]
aggregation = "weighted-max"

[ranking.weights]
description = 1.0
example = 0.9
```

Do not invent default thresholds based on domain assumptions. Defaults should be conservative and documented.

Tie ordering must be deterministic:

```text
score descending
item ID ascending
```

---

# Evidence and tracing

Each ranked item should explain why it matched.

```rust
pub struct SemanticMatchEvidence {
    pub source_kind: SemanticSourceKind,
    pub source_index: Option<usize>,
    pub source_hash: ContentHash,
    pub similarity: f32,
    pub weighted_score: f32,
}
```

Trace:

```rust
pub struct SemanticRankTrace {
    pub module_id: ModuleId,
    pub module_version: ModuleVersion,
    pub collection_id: CollectionId,
    pub embedding_runtime: String,
    pub embedding_model_fingerprint: String,
    pub document_count: usize,
    pub compared_document_count: usize,
    pub candidate_item_count: usize,
    pub thresholds: RankingThresholdTrace,
    pub timings: SemanticRankTimings,
}
```

Raw query text should not be persisted by default.

---

# Evaluation format

## Example `evaluations.toml`

```toml
[[cases]]
id = "create-basic"
collection = "reminder-actions"
query = "Remind me to take my medication on Thursday."
expected_item = "reminder.create"
within_top_k = 1

forbidden_top_1 = [
    "reminder.update",
    "reminder.cancel",
    "reminder.query"
]

[[cases]]
id = "update-basic"
collection = "reminder-actions"
query = "Move my reminder to Friday."
expected_item = "reminder.update"
within_top_k = 1

[[cases]]
id = "unknown-input"
collection = "reminder-actions"
query = "Explain the ownership model of Rust."
expected_abstention = true
```

Metrics:

- Accuracy@1
- Recall@k
- Mean reciprocal rank
- Mean expected-item score
- Mean first-to-second margin
- Forbidden top-1 count
- Abstention precision
- Abstention recall
- Embedding latency
- Ranking latency

Evaluation reports should include both aggregate metrics and individual failures.

---

# Training data export

Semantix does not train models in v1.

It may export deterministic training datasets.

## Pair export

```json
{
  "query": "Move my reminder to Friday.",
  "candidate": "Change the time or details of an existing reminder.",
  "label": 1,
  "item_id": "reminder.update"
}
```

## Triplet export

```json
{
  "anchor": "Move my reminder to Friday.",
  "positive": "Change an existing reminder.",
  "negative": "Create a new reminder."
}
```

Sources:

- Examples become anchors
- Their own item descriptions become positives
- Explicit contrasts become negatives
- Other item descriptions may become configurable negatives

Export must be stable for identical module contents.

---

# CLI behavior

## Validate

```text
semantix module validate reminders/
```

Report:

- Module identity
- Collection count
- Item count
- Semantic-document count
- Evaluation count
- Validation warnings
- Source hash

## Compile

```text
semantix module compile reminders/ \
  --models ./models \
  --output reminders.semx
```

Report stage timings:

```text
source loading
validation
document generation
model resolution
tokenization
embedding
serialization
```

## Inspect

```text
semantix module inspect reminders.semx
```

Show:

- Module ID and version
- Format version
- Embedding runtime and fingerprint
- Dimensions
- Collections
- Item and document counts
- Ranking configuration
- Evaluation count
- Artifact hash

## Rank

```text
semantix module rank reminders.semx \
  --models ./models \
  --collection reminder-actions \
  "Remind me to take medication Thursday"
```

Example output:

```text
1. reminder.create   0.887
2. reminder.update   0.641
3. reminder.query    0.442

Completion: ranked
Margin: 0.246

Evidence for reminder.create:
  example[1]     0.921
  description    0.887
```

## Evaluate

```text
semantix module evaluate reminders.semx --models ./models
```

Support JSON output for automation.

---

# Implementation milestones

## Milestone 1: Source model and validation

Implement:

- `semantix-module` crate
- TOML manifest loading
- Strongly typed identifiers
- Collection and item model
- Opaque metadata
- Ranking configuration
- Evaluation-case loading
- Source hashing
- Validation errors

Exit criteria:

- Example modules load deterministically
- Invalid modules return precise diagnostics
- No model execution occurs yet

## Milestone 2: Semantic document compilation

Implement:

- Description document generation
- Positive-example document generation
- Source identities and hashes
- Named embedding-runtime resolution
- Batched embedding execution
- Output validation
- Compiled-module representation
- Deterministic serialization and loading

Exit criteria:

- A source module compiles into a loadable artifact
- Recompiling identical content produces identical semantic contents and hashes
- Model incompatibility is detected

## Milestone 3: Runtime ranking

Implement:

- Query embedding
- Document similarity
- Top-document selection
- Item aggregation
- Deterministic tie breaking
- Score threshold
- Margin threshold
- Ranking evidence
- Ranking traces

Exit criteria:

- A query returns ranked item IDs
- Semantix does not inspect item metadata
- Ranking works on CPU without CUDA

## Milestone 4: CLI support

Implement all module commands:

```text
validate
compile
inspect
rank
```

Exit criteria:

- The entire workflow can be exercised without writing application code

## Milestone 5: Evaluation and export

Implement:

- Module evaluation runner
- Retrieval and abstention metrics
- JSON and human-readable reports
- Pair export
- Triplet export

Exit criteria:

- A semantic module carries its own regression tests
- Dataset exports are deterministic

## Milestone 6: Hardening and performance

Implement:

- Allocation limits
- Maximum document counts
- Maximum text lengths
- Corrupt-artifact handling
- Atomic output writes
- Concurrent read safety
- Batch-size configuration
- Benchmark commands
- CUDA compatibility testing

Exit criteria:

- Malformed modules and compiled artifacts cannot cause unbounded allocation or panic
- CPU and CUDA produce equivalent ranking order within declared score tolerance

---

# Test plan

## `semantix-module` unit tests

### Manifest validation

Test:

- Missing module ID
- Invalid version
- Unsupported format version
- Duplicate collection IDs
- Duplicate item IDs
- Empty collections
- Items without descriptions or examples
- Invalid score thresholds
- Invalid aggregation configuration
- Invalid source weights
- Unknown evaluation collection
- Unknown expected item
- Invalid opaque metadata

### Document generation

Test:

- One description produces one document
- Every example produces a separate document
- Contrasts do not enter the positive document pool
- Source indexes remain stable
- Source hashes change only when source content changes
- Item ordering does not affect semantic identity
- Generation is deterministic

### Compilation

Test:

- Named embedding runtime resolves
- Missing runtime fails
- Non-embedding decoder fails
- Unexpected dimensions fail
- NaN embeddings fail
- Infinite embeddings fail
- Batch and single-item embedding produce equivalent results
- Source hash is recorded
- Model fingerprint is recorded

### Loading

Test:

- Valid compiled artifact loads
- Invalid magic fails
- Unsupported format version fails
- Truncated artifact fails
- Invalid lengths fail before allocation
- Artifact hash mismatch fails
- Duplicate compiled identities fail

### Ranking

Test:

- Exact vector ranks first
- Results are descending by score
- Ties are ordered by item ID
- Item limit is enforced
- Document limit is enforced
- Unknown collection fails
- Empty query behavior is defined
- Dimension mismatch fails
- Threshold abstention works
- Margin abstention works

### Aggregation

Test every method against hand-calculated fixtures:

```text
Maximum
MeanTopK
WeightedMaximum
```

Property test:

```text
An item's aggregated score cannot exceed the maximum valid weighted
document score for methods where that invariant applies.
```

---

## `semantix-eval` tests

Test:

- Expected top-1 success
- Expected top-k success
- Forbidden top-1 failure
- Expected abstention success
- Unexpected abstention failure
- MRR calculation
- Accuracy calculation
- Margin calculation
- Empty evaluation set
- Stable report ordering
- JSON report round trip

---

## CLI integration tests

Test:

```text
module validate
module compile
module inspect
module rank
module evaluate
module export-pairs
module export-triplets
```

Validate exit codes:

```text
0 = success
2 = validation failure
3 = model/runtime failure
4 = evaluation regression
5 = corrupt artifact
```

Do not depend on terminal-formatted output in semantic assertions. Use JSON output where possible.

---

## Cross-backend tests

Using a fixed small model:

- CPU and CUDA embeddings remain within configured tolerance
- CPU and CUDA return the same ranked item ordering
- Provider fallback works
- Compilation on CPU can be queried on CUDA when the model fingerprint matches
- Compilation and querying reject different embedding-model fingerprints

---

## Determinism tests

For fixed:

```text
module source
model package
runtime configuration
Semantix version
```

verify:

- Document identities are stable
- Source hashes are stable
- Item ordering is stable
- Compiled semantic contents are stable
- Ranking order is stable
- Evaluation reports are stable
- Exported pairs and triplets are stable

Binary artifact bytes may include explicitly excluded build metadata only when documented.

---

## Security and robustness tests

Test:

- Oversized TOML strings
- Excessive item counts
- Excessive example counts
- Deep metadata nesting
- Invalid UTF-8 paths
- Path traversal
- Symlink escape where module directories are used
- Corrupt compiled vectors
- NaN and infinity
- Huge declared vector dimensions
- Duplicate identities
- Unexpected extra files
- Model fingerprint spoofing
- Malformed JSON metadata
- Interrupted output write

Source modules and compiled artifacts must be treated as untrusted input.

---

## Performance benchmarks

Measure:

- Source loading
- Manifest validation
- Document generation
- Model loading
- Document embedding throughput
- Query embedding latency
- Similarity scan latency
- Aggregation latency
- Compiled-module load time
- Peak memory

Initial benchmark sizes:

```text
100 items
1,000 items
10,000 items
50,000 semantic documents
```

Brute-force in-memory scanning is sufficient for v1. Do not add an approximate vector index without measurements demonstrating the need.

---

# End-to-end acceptance test

Create a semantic module containing:

```text
reminder.create
reminder.update
reminder.cancel
reminder.query
```

Compile it using an existing Semantix embedding model.

Query:

```text
Remember to take your medication on Thursday.
```

Expected:

1. The configured embedding runtime executes through the existing adapter, executor, and decoder interfaces.
2. `reminder.create` ranks first.
3. The result includes matched description or example evidence.
4. No application-specific code executes.
5. Metadata is returned unchanged.
6. The result can abstain when thresholds are not satisfied.
7. The evaluation suite reports the case correctly.
8. Pair and triplet exports include usable training records.

Then create a second module with unrelated item IDs and descriptions.

No Semantix Rust code may change. The second module must compile and rank through the same implementation.

---

# Non-goals

Do not implement:

- Application capability schemas
- Entities, roles, effects, or operations as Semantix concepts
- Application routing
- Slot extraction
- LLM integration
- MCP integration
- Persistent vector databases
- Global module installation
- Module enablement policy
- Online learning
- Model training
- Automatic model replacement
- Domain-specific Rust logic
- Approximate nearest-neighbor search
- Cross-module dependency resolution

The resulting boundary should remain:

> Semantix executes semantic models and ranks opaque semantic items. Applications define what those items mean and what happens after ranking.