# Local benchmark baseline

The `benchmark` CLI command keeps the workload fixed: one MiniLM query and
candidate sets containing 100 or 1,000 short, variably sized texts. Ranking
embeds the query once. Batch-1 is the sequential baseline; batch-32 tokenizes
and executes the candidates in groups of 32.

Run the command in release mode and record the result alongside hardware and
driver changes:

```powershell
cargo run --release -p semantix-cli -- benchmark .\models\all-minilm-l6-v2 --iterations 3 --batch-size 32
cargo run --release -p semantix-cli --features cuda -- benchmark .\models\all-minilm-l6-v2 --device cuda --iterations 3 --batch-size 32
```

The command reports tokenizer adaptation, ONNX inference, and decoder pooling
separately for a single embedding. These timings identify whether a future
regression is in preprocessing, model execution, or postprocessing rather
than hiding it inside one end-to-end number.

## 2026-07-30 baseline

Model: `Xenova/all-MiniLM-L6-v2` ONNX package. Host: Windows, AMD Ryzen 9
9900X, NVIDIA GeForce RTX 5080 (driver 576.88). Values are means of three
release-mode runs; rank timings include embedding the query once.

| Measure | CPU | CUDA |
| --- | ---: | ---: |
| Model load | 214.39 ms | 218.16 ms |
| Tokenizer | 0.04 ms | 0.03 ms |
| Inference | 1.47 ms | 1.36 ms |
| Pooling + normalization | 2.07 µs | 1.93 µs |
| Rank 100, batch 1 | 182.21 ms | 184.40 ms |
| Rank 100, batch 32 | 56.21 ms | 61.84 ms |
| Rank 1,000, batch 1 | 1848.02 ms | 1847.19 ms |
| Rank 1,000, batch 32 | 553.93 ms | 561.58 ms |

Batching reduced CPU rank-1,000 latency by 70% for this workload. At batch 32
on this host, CUDA was near CPU rather than faster; larger batches or an
offline indexing workload are the next measurements to use when evaluating GPU
throughput.
