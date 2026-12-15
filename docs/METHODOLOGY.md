# Measurement protocol

Use release-generic or release (GCC -O3 -DNDEBUG, no fast math). Record
the revision, hw.json and CSV with each run. The cloud machine is shared,
unpinned and CPU quota limited. A guest clock or nominal frequency cannot
establish a host turbo frequency. Use the median of three post-warmup
AVX2 FMA loops for measured peak (GFLOP/s) and single-thread STREAM-style
copy and triad (decimal GB/s). Copy counts read and write, triad counts two
reads and one write. No write-allocate adjustment.

Discard at least one warmup. Report median, nearest-rank p95 and population
CV in percent. Repeat noisy samples once above 5% CV, retain the second
distribution and flag remaining noise. Small sample p95 may equal maximum.
Keep setup and packing separate from steady-state inference. Fix seed and
thread count. Prevent dead-store elimination by consuming output addresses.
For square GEMM use 2n³ FLOPs, compulsory traffic 12n² bytes, ideal roof
min(measured FMA, intensity × triad bandwidth). V2 is the fair baseline.
Compare CPU outputs with torch at atol 1e-5 and rtol 1e-4. Include scratch
consistently, separate alignment from live payload, and report RSS separately
from application allocations.

## v4 serving and graph concurrency

Run `make bench-serving` on an otherwise idle machine. The serving sweep
submits 32 requests in a burst and drains all tickets before the next
burst. Measure wall time through result retrieval, and separately record
each request from native enqueue through generation and KV release. Report
tokens divided by median burst time and pooled request p50/p95. Compare
every output to batch one. The graph sweep times one Python runtime call,
checking both branch configurations against synchronous output outside
the timer. Discard three warmups, then use 11 bursts or 101 graph calls.
Retry once above 5% wall-time CV. Save both attempts and report the last.

## v5 emulated placement

`make bench-emulation` uses 24 isolated linear layers for calibration.
Fit only their median compute time per location (including queue waits)
and median time per copied byte from actual paced transfers. Freeze those
coefficients before running six held-out chains. Reject any held-out layer
whose (M,K,N) matches a calibration shape. Use host and device endpoints,
alternating layers starting on host, and the optimizer's mask. Time each
unique mask once per trial and reuse observations for identical policies.

Time native execution inclusive of data movement and queue waits. Exclude
graph preparation, weight upload, Python conversion and correctness
checks. Rotate the order across 21 trials after three warmups per mask.
If any elapsed-time CV exceeds 5%, repeat the entire case once. Report
the last round, retaining both in the trace. Check every output against
PyTorch. MAPE is the arithmetic mean of 100 times absolute modeled minus
measured latency divided by measured median latency, once per unique
(case, mask) pair. Report per-policy MAPE separately. All device timings
and placement comparisons describe CPU emulation.

## Release comparisons

Use `make bench-compare` after installing `requirements-bench.txt`. The
comparison adapter builds Eigen and a pinned llama.cpp revision outside
the wheel. Use an AVX2/FMA Linux host. Compare synchronous Python calls
including result materialization. Allow each runtime its normal weight
layout and setup optimizations. Keep loading and conversion outside timing.
Use one compute thread, five warmups and 51 rotated trials per engine.
Repeat a group once if any CV exceeds 5%. Save both rounds and report
the last median, p95 and CV. Run targets sequentially on an idle host.

For linear inference use exactly the same FP32 X and W with no bias,
Y = X Wᵀ, and check against FP64 NumPy rounded to FP32. Use absolute
tolerance 1e-5 and relative tolerance 1e-4. For GPT use the same seeded
parameters, tied embeddings, positions, prompt and teacher-forced tokens
with FP32 KV storage. Compare all 17 logit vectors to PyTorch and require
matching argmax. GGML uses a different GELU approximation. Allow 5e-4
absolute error for llama.cpp and retain the AstraRT tolerances. Report
the maximum absolute differences. Prefill measures 32 IDs after reset.
Decode measures 16 calls following an untimed fresh prefill. Neither
phase includes tokenization or sampling.
