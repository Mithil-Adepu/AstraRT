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
