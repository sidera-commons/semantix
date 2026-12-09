# Semantix

Semantix is a standalone, offline semantic-inference runtime for portable models.
It converts application inputs into named tensors, executes a model through a
pluggable backend, and decodes the output into stable typed values.

The workspace deliberately contains no application domain, LLM, networking,
authorization, planning, or state-mutation concerns.

## Status

This is the initial `0.1.0` implementation. The core runtime, common adapters,
decoders, package manifests, evaluation helpers, CLI, and an optional ONNX
Runtime backend are maintained as separate crates so application-facing types
never expose backend-specific APIs.

## Crates

- `semantix-core`: backend-neutral runtime contracts and tensor types.
- `semantix-adapters`: standard input-to-tensor adapters.
- `semantix-decoders`: reusable tensor-output decoders.
- `semantix-package`: declarative package manifest loading and validation.
- `semantix-ort`: optional ONNX Runtime (`ort`) executor.
- `semantix-eval`: deterministic conformance helpers.
- `semantix-module`: compile and rank opaque semantic-module items with existing embedding runtimes.
- `semantix-cli`: package inspection and local execution tooling.
- `semantix`: convenience facade with opt-in backend features (`text-embeddings` exposes `PackageEmbedder` and `TextPackageRuntime`).

See [the v0 project brief](docs/v0-project.md) for scope and architecture.
See [model packages](docs/model-packages.md) and the [v0 research record](docs/research.md)
for the package format and verified integration assumptions.
See [local benchmarks](docs/benchmarks.md) for the repeatable CPU and CUDA
batching baseline.
See [observability](docs/observability.md) for opt-in `tracing` and `metrics`
integration in standalone applications.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
