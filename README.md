# AstraRT

A C++17 CPU inference runtime for fixed-shape float32 graphs and GPT generation. The project
studies how buffer lifetimes, cache locality and kernel selection affect
inference latency. See [the specification](ASTRART_SPEC.md) and
[engineering log](docs/DESIGN_DECISIONS.md).

[Architecture](docs/ARCHITECTURE.md) · [Memory](docs/MEMORY_DESIGN.md) · [Benchmark report](docs/BENCHMARKS.md) · [Methodology](docs/METHODOLOGY.md)

```mermaid
flowchart LR
  A[PyTorch FX] --> B[Graph JSON and aligned weights]
  B --> C[Validate and optimize]
  C --> D[Plan arena and scratch]
  D --> E[Run CPU kernels]
  E --> F[Outputs and optional trace]
```

## Install AstraRT 1.0.1

[GitHub release](https://github.com/Mithil-Adepu/AstraRT/releases/tag/v1.0.1) · [API and compatibility](docs/RELEASE.md) · [External CPU comparisons](docs/BENCHMARKS.md#release-cpu-comparisons)

For CPython 3.12 on compatible x86-64 Linux systems, install the wheel
in a virtual environment with OpenMP, zlib and the C++ runtime available.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install https://github.com/Mithil-Adepu/AstraRT/releases/download/v1.0.1/astrart-1.0.1-cp312-cp312-linux_x86_64.whl
astrart-generate --help
```

For a local source build use `python -m pip install .` from the checkout.
Inference accepts exported graphs and GPT checkpoints without PyTorch.
The exporter and random-weight demo require PyTorch. No trained weights
are included.

## Run the demo

Use Linux x86-64 with GCC, OpenMP, Python development headers, zlib
development headers, Git, Make, CMake 3.20+ and Ninja. The tested setup
uses Python 3.12 and GCC 14. CMake fetches GoogleTest, nlohmann_json and
pybind11 from tagged releases. Allow network access on first configure.

```sh
git clone https://github.com/Mithil-Adepu/AstraRT.git
cd AstraRT
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt cmake ninja build
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
make test
export PYTHONPATH="$PWD/python:$PWD/build/release"
python python/demo.py mlp
python python/demo.py transformer
```

The demos check against torch, then write graph.json, weights.bin,
trace.json and activations.npz under `build/demo/<model>/`. Use `unit`
for the small attention configuration. The runtime can also load an
exported graph in a process without torch.

```python
import numpy as np
from astrart import Runtime

runtime = Runtime.load("build/demo/mlp", fuse=True, prepack=True)
output = runtime.run(np.ones((8, 64), dtype=np.float32))
print(output.shape, runtime.native.stats())
```

## v2A · GPT generation

After the setup above, exercise the single-sequence decoder with

```sh
python python/generate.py "Astra" --tokens 12 --temperature 0.8 --top-k 10
make bench-gpt
```

The offline demo uses random weights to test token generation. The native
decoder supports static prompt buckets, preallocated KV storage, online
causal attention and fused residual normalization. The eight-layer benchmark
measured 168.66 prompt tokens/s and 37.12 decode tokens/s on one VM thread.
See the [GPT guide](docs/V2A.md) and [measurements](docs/BENCHMARKS.md#v2a--prefill-and-cached-decode).

## v2B · Paged KV cache

Use [the paged decoder](docs/V2B.md) to interleave multiple sequences on
one model. Create a sequence, append individual tokens and free its blocks
for reuse. The runtime serializes calls and rejects stale handles.

Run `make bench-paged` for the [mixed-length and full-context comparison](docs/BENCHMARKS.md#v2b--mixed-length-kv-storage).
Eight mixed-length sequences fit in 512 KiB of KV storage versus 1 MiB
with v2A. Full contexts needed the same memory and paging added latency.

## v3 · Projection precision

Pass `--precision fp16`, `bf16` or `int8` to the v2A generator. Both GPT
cache layouts convert projection weights on load and accumulate in FP32.
FP32 remains the default. In the larger benchmark, INT8 gave the fastest
median decode and FP32 gave the fastest prefill.

See the [precision guide](docs/V3.md) for Python examples and evaluation.
Run `make bench-precision` to repeat the [measurements](docs/BENCHMARKS.md#v3-projection-precision).

## v4 · Concurrent serving

Use `load_server` to submit greedy generation requests and collect completion
tickets. The worker batches active sequences and reserves KV capacity before
admission. Graph runtimes also support optional inter-op parallelism.

See the [serving guide](docs/V4.md) for examples. Run `make bench-serving`
to reproduce the [throughput and latency study](docs/BENCHMARKS.md#v4-concurrent-serving).

## v5 · Emulated placement

Run `make bench-emulation` to calibrate a cost model, select layer
placements and measure the results on held-out dense networks. Both
locations execute on CPU. The emulated device has its own queue and
storage with bandwidth-limited copies. This experiment is opt-in.

See the [v5 guide](docs/V5.md) and [measured results](docs/BENCHMARKS.md#v5-emulated-placement).

## Test and measure

```sh
make sanitize
make test-wheel
make bench
python -m pip install -r requirements-bench.txt
make bench-compare  # includes the pinned llama.cpp CPU build
# make bench-all    # runs all milestone suites and the release comparison
make baseline  # optional long V1/V2 sweep through 2048
cmake --preset tsan && cmake --build --preset tsan -j2
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 ASTRA_FIXTURES="$PWD/build/fixtures" ctest --test-dir build/tsan --output-on-failure
```

For C++ only, configure a fresh checkout with `cmake --preset release`,
build with `cmake --build --preset release -j2` and run
`ctest --test-dir build/release --output-on-failure`. Exported fixture
checks need `make test`. The benchmark sweep assumes AVX2. It writes to
`build/results` and preserves the committed measurements. Select an
individual kernel with `build/release/gemm_bench 6 512 2` for V6, N=512,
two threads. Use `ASTRA_FORCE_ISA=scalar` for portable kernels.

## v1 measurements

On the recorded Xeon VM, the fused and prepacked batch-8 MLP used a
4096-byte activation arena. Its median time was 4.29 µs versus 10.89 µs
for PyTorch CPU. The transformer took 9.30 ms versus 5.32 ms for PyTorch.
MLP tail timings varied sharply. See the [raw data](docs/results) before
extrapolating.

![GEMM roofline](docs/roofline.png)

## v1 scope and limitations

Fixed positive shapes of rank 1–4, contiguous float32 external arrays,
one executor per caller and an explicit operator whitelist. The Python
wrapper makes strided input contiguous. Native callers can opt into staging.
Training, dynamic sequence lengths, GPU execution and general PyTorch model
coverage are outside v1. CPU tuning reflects a shared VM with a two-CPU
quota. Extra threads and packing can slow small inputs.

## Milestones

| Version | Work in order | Acceptance evidence |
|---|---|---|
| v1 M1 | Checked views → hardware probe → allocation tests → reference operators | Sanitizers, hardware JSON and baseline CSV |
| v1 M2 | Block → pack → SIMD → tune | Odd sizes, scalar fallback, roofline |
| v1 M3 | Trace → serialize → validate → bind → execute | PyTorch comparisons and malformed files |
| v1 M4 | Plan lifetimes → check overlap → prepack → fuse → parallelize | Allocation counter, memory and scaling studies |
| v1 M5 | Attention → transformer → trace → report | Per-layer and end-to-end comparisons |
| v2A | Prefill and decode → bucket checks → sampling | [Logits, tokens/s and roofline](docs/V2A.md) |
| v2B | Paged KV → reclamation | [Ownership and fragmentation](docs/V2B.md) |
| v3 | Mixed precision → quantization → error analysis | [Logit error and measured decode cost](docs/BENCHMARKS.md#v3-projection-precision) |
| v4 | Scheduling → batching → concurrency tests | [Tail latency and race checks](docs/V4.md#reproduce-the-checks) |
| v5 | Emulation → calibration → placement experiments | [Held-out prediction error and emulated timings](docs/BENCHMARKS.md#v5-emulated-placement) |
| Release 1.0.1 | Package → compare → regression CI → verify | [Release guide](docs/RELEASE.md) |
