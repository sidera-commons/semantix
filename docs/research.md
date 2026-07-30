# v0 research record

This record distinguishes facts verified during implementation from product
choices made for v0.

## Verified integration facts

- `ort` `2.0.0-rc.13` is the current crate release selected for this workspace.
  Its declared MSRV is Rust 1.88, so the workspace MSRV is set to 1.88. It
  exposes `Session::builder`, `commit_from_file`, named `SessionInputs`, and a
  mutable `Session::run` API. Sources: [crate metadata](https://crates.io/crates/ort/2.0.0-rc.13)
  and [API documentation](https://docs.rs/ort/2.0.0-rc.13/ort/).
- The ORT session API requires mutable access for inference. `semantix-ort`
  therefore holds each loaded session in a `Mutex`; calls against one loaded
  model are serialized, while the backend-specific synchronization remains
  outside `semantix-core`.
- `ort` exposes an opt-in `cuda` feature and a CUDA execution-provider API.
  The Semantix facade forwards this as its opt-in `cuda` feature. The baseline
  executor remains CPU-oriented.
- Hugging Face `tokenizers` `0.23.1` can load a local `tokenizer.json` with
  `Tokenizer::from_file` and tokenize locally. The optional `hf-tokenizers`
  adapter is intentionally file-based and does not use the crate's HTTP
  feature. Source: [tokenizers API](https://docs.rs/tokenizers/0.23.1/tokenizers/tokenizer/struct.Tokenizer.html).
- `tracing` `0.1.44` exposes spans as contextual periods of execution and its
  `debug_span!` macro records structured fields without requiring a subscriber
  to be installed by the library. `metrics` `0.24.6` exposes counter and
  histogram handles through facade macros; the application chooses and
  installs the recorder. Sources: [tracing spans](https://docs.rs/tracing/0.1.44/tracing/span/)
  and [metrics counters](https://docs.rs/metrics/0.24.6/metrics/macro.counter.html).

## v0 decisions and bounds

- Core contracts use owned, serializable tensors and never depend on `ort` or
  `tokenizers`; this is enforced by the `semantix-core` dependency manifest.
- The first ORT bridge supports `f32`, `i64`, and `u8` tensor values. Boolean,
  strings, float64, sparse, sequence, map, and optional tensors are rejected
  with clear backend errors rather than silently converted.
- `download-binaries` is enabled for the optional ORT crate to provide a
  straightforward CPU setup. It may fetch a runtime library at Cargo build
  time. Inference itself performs no network operations, and users needing a
  fully offline build can disable default features and provide ORT according to
  upstream's deployment options.
- CUDA feature compilation validates the dependency configuration only. Actual
  CUDA execution requires compatible ONNX Runtime, CUDA, and driver libraries
  on the deployment host, so it is not a portable CI expectation.
- The evaluation crate provides deterministic case execution. A real-model
  corpus is deliberately not embedded in this initial repository; each package
  should add representative local inputs and expected semantic outputs before
  release certification.
