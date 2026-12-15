# AstraRT

A C++17 CPU inference runtime for fixed-shape float32 graphs. The project
studies how buffer lifetimes, cache locality and kernel selection affect
inference latency. See [the specification](ASTRART_SPEC.md) and
[engineering log](docs/DESIGN_DECISIONS.md).

## Build on Linux

Install GCC with OpenMP, CMake 3.20+, Ninja, Git and Python 3.9+.
GoogleTest is fetched at configure time. From the repository root run

```sh
for preset in release asan-ubsan; do
  cmake --preset "$preset"
  cmake --build --preset "$preset" -j2
  ctest --test-dir "build/$preset" --output-on-failure
done
python3 tools/hwchar/run.py build/release/hwchar > local-hw.json
build/release/gemm_bench > local-gemm.csv
```

Use [the measurement protocol](docs/METHODOLOGY.md) before drawing conclusions.
A VM's exposed CPU topology can exceed its scheduling quota.

## Delivery plan

| Version | Work in order | Acceptance evidence |
|---|---|---|
| v1 M1 | Checked views → hardware probe → allocation tests → reference operators | Sanitizers, hardware JSON and baseline CSV |
| v1 M2 | Block → pack → SIMD → tune | Odd sizes, scalar fallback, roofline |
| v1 M3 | Trace → serialize → validate → bind → execute | PyTorch comparisons and malformed files |
| v1 M4 | Plan lifetimes → check overlap → prepack → fuse → parallelize | Allocation counter, memory and scaling studies |
| v1 M5 | Attention → transformer → trace → report | Per-layer and end-to-end comparisons |
| v2A / v2B | Prefill and decode → bucket checks → paged KV | Logits, tokens/s, block ownership |
| v3 | Mixed precision → quantization → error analysis | Accuracy and measured decode cost |
| v4 | Scheduling → batching → concurrency tests | Tail latency and race checks |
| v5 | Emulation → calibration → placement experiments | Held-out prediction error and emulated timings |

Later versions require review of the preceding version's results and bottleneck.
