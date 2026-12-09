# Model packages

A Semantix package is a local directory containing `model.toml` and its model
asset. The loader resolves the directory first, rejects paths that escape it,
and requires the declared model asset to exist.

Use [`scripts/download-hf-onnx-model.sh`](../scripts/download-hf-onnx-model.sh) on Linux/macOS
or [`scripts/download-hf-onnx-model.ps1`](../scripts/download-hf-onnx-model.ps1) on Windows
to download a public or authenticated Hugging Face model, its `tokenizer.json`,
and common metadata into a starter package. Existing files are left untouched
unless `--force` / `-Force` is specified. When run from this workspace, both
scripts inspect the downloaded ONNX graph and write `[[inputs]]` / `[[outputs]]`
to `model.toml`. Use `--refresh-manifest` / `-RefreshManifest` to update an
existing manifest without downloading the model again.

```text
topic-classifier/
├── model.toml
└── model.onnx
```

```toml
adapter = "hf-tokenizer"
decoder = "classification"

[model]
id = "topic-classifier"
version = "1.0.0"
path = "model.onnx"
format = "onnx"

[[inputs]]
name = "input_ids"

[[inputs]]
name = "attention_mask"

[[outputs]]
name = "logits"
shape = [1, 3]

[metadata]
labels = "technology,science,other"
```

Omit `shape` when an ONNX graph has dynamic dimensions. TOML has no `null`
literal; Semantix treats an omitted shape as unspecified.

The command-line validator performs this package validation without loading or
executing the model:

```powershell
cargo run -p semantix-cli -- validate .\topic-classifier
cargo run -p semantix-cli -- inspect .\topic-classifier
```

## DistilBERT smoke test

Use `inspect-onnx` before authoring a package; it reads the model's actual I/O
names, shapes, and element types. For the ONNX Model Zoo DistilBERT Opset 18
artifact, the contract is `input_ids` (`int64`, `[1, 128]`), `attention_mask`
(`float32`, `[1, 128]`), and output `677` (`float32`, `[1, 128, 768]`).

Place the matching local `tokenizer.json` beside the ONNX asset and use this
package declaration:

```toml
adapter = "hf-tokenizer"
decoder = "embedding-mean-pool"

[model]
id = "distilbert"
version = "1.0.0"
path = "distilbert_Opset18.onnx"
format = "onnx"

[[inputs]]
name = "input_ids"
shape = [1, 128]

[[inputs]]
name = "attention_mask"
shape = [1, 128]

[[outputs]]
name = "677"
shape = [1, 128, 768]
```

```powershell
cargo run -p semantix-cli -- inspect-onnx .\distilbert\distilbert_Opset18.onnx
cargo run -p semantix-cli -- run .\distilbert "Semantix turns models into useful software."
cargo run -p semantix-cli -- compare .\distilbert "Semantix turns models into useful software." "Semantix makes machine-learning models portable and usable."
cargo run -p semantix-cli -- rank .\distilbert "Cheese smells bad." "The cheese has an unpleasant odor." "Brad is not here."
```

`run` applies the model's fixed-length padding/truncation, determines the
declared ONNX types, mean-pools only non-padding token embeddings, and
L2-normalizes the resulting 768-dimensional sentence vector. `compare` reports
cosine similarity for two such vectors. This base model returns embeddings; it
does not produce classification labels.

`rank` embeds its query once, embeds each candidate, and prints candidates in
descending cosine-similarity order. Equal scores retain the candidate order
given on the command line.

For dynamic-batch transformer models, `rank` batches candidates by default.
The Hugging Face tokenizer pads each batch only to its longest sequence, then
Semantix runs one ONNX execution and mean-pools one embedding per batch item.
Set `--batch-size` to control the maximum batch size:

```powershell
cargo run --release -p semantix-cli -- rank .\models\all-minilm-l6-v2 `
  "Cheese smells bad." `
  "The cheese has an unpleasant odor." `
  "Brad is not here." `
  "The server restarted." `
  --batch-size 32
```

Models with a fixed batch dimension are also accepted. Semantix uses that
fixed size and pads only the final batch with a duplicate candidate, discarding
the corresponding extra embeddings before ranking.

## Local baseline benchmark

For a repeatable local baseline, use an embedding model package with the
fixed MiniLM-style benchmark corpus:

```powershell
cargo run --release -p semantix-cli -- benchmark .\models\all-minilm-l6-v2
```

The command reports one model-load time, separated tokenizer/inference/pooling
timings for a single embedding, and both sequential (`batch 1`) and batched
ranking timings. Model load includes package, tokenizer, graph inspection, and
ONNX Runtime session setup; `compare` is the vector-only cosine calculation.
Pass
`--iterations 3` (or another positive count) to average each warm operation
across repeated runs when recording a baseline. Use `--batch-size` to choose
the batched ranking size (the default is 32).

CUDA is opt-in. Build the CLI with its CUDA feature, then request the CUDA
execution provider explicitly (device zero):

```powershell
cargo run --release -p semantix-cli --features cuda -- benchmark .\models\all-minilm-l6-v2 --device cuda --iterations 3
```

The same `--device cuda` option is available for `run`, `compare`, and `rank`.
CUDA execution requires a CUDA-capable NVIDIA GPU and ONNX Runtime libraries
compatible with its CUDA and driver versions. Without the CLI feature, a CUDA
request fails before model loading with the command needed to rebuild it.
