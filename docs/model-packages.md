# Model packages

A Semantix package is a local directory containing `model.toml` and its model
asset. The loader resolves the directory first, rejects paths that escape it,
and requires the declared model asset to exist.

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
shape = [1, null]

[[inputs]]
name = "attention_mask"
shape = [1, null]

[[outputs]]
name = "logits"
shape = [1, 3]

[metadata]
labels = "technology,science,other"
```

The command-line validator performs this package validation without loading or
executing the model:

```powershell
cargo run -p semantix-cli -- validate .\topic-classifier
cargo run -p semantix-cli -- inspect .\topic-classifier
```
