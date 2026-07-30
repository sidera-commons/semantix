# Observability

Semantix libraries are usable without a logging or metrics implementation.
Observability is opt-in and never configures a process-global `tracing`
subscriber or `metrics` recorder. The application owns both choices.

## Enable it

Use the facade crate for a complete embedding runtime:

```toml
[dependencies]
semantix = { version = "0.1.0", features = ["ort", "hf-tokenizers", "tracing", "metrics"] }
```

Or depend on `semantix-core` directly when providing custom adapters,
executors, or decoders:

```toml
[dependencies]
semantix-core = { version = "0.1.0", features = ["tracing", "metrics"] }
```

`tracing` and `metrics` are additive and independent. Neither is enabled by
default, and neither changes semantic results, runtime contracts, or the
backend selection.

An application can install its preferred subscriber and recorder during its
own startup. For example, `tracing-subscriber` can receive Semantix spans, and
any exporter compatible with the `metrics` facade can receive measurements.
Do not initialize either inside a library constructor.

## Tracing points

With the `tracing` feature, Semantix emits `DEBUG`-level spans and completion
or failure events under the `semantix::runtime` target. Text inputs and tensor
values are deliberately never recorded.

| Span | Fields | Meaning |
| --- | --- | --- |
| `semantix.runtime.model_load` | `model_id`, `model_version`, `backend` | Loading one registered model. |
| `semantix.runtime.execute` | `model_id`, `model_version`, `backend` | Input adaptation, inference, and decoding for one request. |

Successful execution events contain `input_adaptation_seconds`,
`model_execution_seconds`, and `output_decoding_seconds`. Failure events carry
a bounded `stage` field and the error display text.

## Metrics points

With the `metrics` feature, Semantix emits these metrics. All duration
histograms use seconds. The only dynamic label is `backend`; model IDs are not
metric labels so applications do not accidentally create unbounded cardinality.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `semantix_runtime_model_loads_total` | counter | `backend` | Successfully loaded models. |
| `semantix_runtime_model_load_seconds` | histogram | `backend` | Model-load duration. |
| `semantix_runtime_model_load_failures_total` | counter | `backend`, `stage` | Model-load failures. |
| `semantix_runtime_executions_total` | counter | `backend` | Successfully decoded runtime requests. |
| `semantix_runtime_execution_seconds` | histogram | `backend` | Full successful runtime pipeline duration. |
| `semantix_runtime_input_adaptation_seconds` | histogram | `backend` | Adapter/tokenizer duration. |
| `semantix_runtime_model_execution_seconds` | histogram | `backend` | Backend inference duration. |
| `semantix_runtime_output_decoding_seconds` | histogram | `backend` | Decoder duration, including embedding pooling and normalization. |
| `semantix_runtime_execution_failures_total` | counter | `backend`, `stage` | Request failures. |

`stage` is one of `model_lookup`, `adapter_lookup`, `decoder_lookup`,
`input_adaptation`, `model_execution`, `output_decoding`, or `model_load`.
These names are a compatibility surface for dashboards and alerts.
