# AstraRT 1.0.1

## Compatibility fix

The original 1.0.0 wheel built on a rolling runner required glibc 2.43.
Version 1.0.1 pins the Linux wheel build to Ubuntu 24.04 and checks its
glibc symbol requirements against 2.39 before publishing. Use this wheel
on compatible systems with glibc 2.39 or newer, or build from source.
The graph, checkpoint and Python interfaces are unchanged.

## Install and verify

The v1–v5 names describe engineering milestones. The first Python
distribution was 1.0.0. Download the wheel, source archive and SHA256SUMS
from the [GitHub release](https://github.com/Mithil-Adepu/AstraRT/releases/tag/v1.0.1).
Use a clean directory with all three files for the checksum command.

```sh
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ./astrart-1.0.1-cp312-cp312-linux_x86_64.whl
python -c 'from importlib.metadata import version; print(version("astrart"))'
astrart-generate --help
astrart-eval --help
```

The wheel targets CPython 3.12 on modern glibc Linux x86-64. It depends
on libgomp, libstdc++ and zlib and carries a platform-specific Linux tag.
Use a source build if the Python ABI or system libraries differ. With
GCC, Python development headers, OpenMP and zlib development files installed,
run `CC=gcc CXX=g++ python -m pip install ./astrart-1.0.1.tar.gz`.
The build uses isolated CMake, pybind11 and nlohmann-json dependencies.
Source metadata permits Python 3.9 and newer. Release CI exercises 3.12.

For the optional demo install PyTorch CPU into the same environment.
Run in a scratch directory as the demo writes `build/demo/gpt.npz`.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
astrart-generate Astra --tokens 8 --precision fp16
astrart-generate Astra --checkpoint build/demo/gpt.npz --tokens 8 --precision int8
printf 'Small test sample for the scoring API.\n' >sample.txt
astrart-eval build/demo/gpt.npz sample.txt
```

The checkpoint contains random weights. Text output is arbitrary. The
commands check installation, numerical execution and scoring.

## API stability

| Surface | 1.x compatibility commitment |
|---|---|
| `astrart.Runtime.load(path, **options)`, `run(*inputs)` | Keep existing synchronous calls, float32 input validation and output ordering. |
| `astrart_gpt.load`, `load_paged`, `generate`, `sample` | Keep documented generation calls, precision names and FP32 default. |
| `astrart_export.export`, `astrart_export.gpt.export_gpt` | Preserve export of the documented operator subset. PyTorch is optional for inference. |
| Graph and weight version 1, GPT archive version 2 | Keep readers for these versions and reject unknown formats. |
| Serving, inter-op scheduling and device emulation | Experimental. Timing fields, concurrency options and model coefficients may evolve. |
| Underscored modules, C++ types, internal layouts and benchmark files | No binary compatibility guarantee. Recompile native consumers with the matching headers. |

A breaking change to a stable entry point or supported reader requires
a major version. Additive options belong in minor versions. Fixes can
change floating-point roundoff within the documented tolerances. Keep
one owner per mutable graph or decoder. Server tickets are single-use.
Model files and input arrays must come from trusted sources.

## Build and reproduce

Use the [source checkout setup](../README.md#run-the-demo). Run from the
repository root so benchmark metadata can record the Git revision.

| Command | Output or check |
|---|---|
| `make sanitize` | Release and ASan/UBSan native suites, fixtures, Python tests |
| `make test-wheel` | Source archive, wheel built from that archive, installed exporter and inference without torch |
| `make bench` | GEMM, memory, MLP and transformer results in `build/results` |
| `make bench-gpt`, `make bench-paged` | Single-sequence and paged KV workloads |
| `make bench-precision`, `make bench-serving` | Precision and burst studies |
| `make bench-emulation` | Held-out cost model and emulated placement |
| `make bench-compare` | Matched linear projection and GPT results under `build/results/release` |
| `make bench-all` | All the benchmark suites above, serially with default Make settings |

For external comparisons install `python -m pip install -r requirements-bench.txt`
in addition to the source checkout requirements and CPU Torch. Use a recent
Python 3.12 environment with Git, AVX2 and FMA. The reference target clones
llama.cpp b6500 at commit `a7a98e0`, verifies the revision and builds the
CPU library locally. Set `JOBS=2` on small machines. Do not run other
benchmarks concurrently. The full suite needs several GiB of memory.
The optional historical `make baseline` sweep through 2048 is separate.
See [methodology](METHODOLOGY.md) and [results](BENCHMARKS.md#release-cpu-comparisons).

## Performance CI

On pushes to main and pull requests the workflow builds both revisions
on one runner. A pair consists of each binary's median of 11 timings.
Alternate order across nine pairs for V2 at 128, V5 at 256 and 512,
and two-thread V6 at 512. If at least seven pairs are over 30% slower,
repeat all nine. Fail only if the second set also crosses that threshold.
The paired-GEMM artifact records revisions, CPU details and measurements.
This gate targets sustained kernel regressions. It does not guarantee
end-to-end performance, GPT latency or a universal throughput floor.

The CI wheel job bundles a source distribution and a tested wheel. The
sanitizer jobs cover native code. ThreadSanitizer limits GNU OpenMP to
one thread while exercising C++ queues and concurrent clients. Its job
is advisory, so inspect its individual result before releasing.
