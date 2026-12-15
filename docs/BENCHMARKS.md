# CPU benchmark results

## M1 · Single-thread square GEMM

Revision `d26af61` · INTEL(R) XEON(R) PLATINUM 8573C · c++ (Debian 14.2.0-19) 14.2.0 · release

[Host and raw probe data](../hw.json) · [Timing CSV](results/m1.csv) · [Methodology](METHODOLOGY.md)

One warmup, 11 samples through 512, three thereafter. A star marks CV above 5% after retry. The VM exposes three vCPUs with a two-CPU quota. The scalar reference accesses B by column, which is especially expensive at large power-of-two strides. Use V2 for optimization comparisons.

| n | V1 GFLOP/s | V2 GFLOP/s |
|---:|---:|---:|
| 64 | 4.9047 ★ | 23.5455 |
| 128 | 2.2278 ★ | 18.9604 ★ |
| 256 | 1.8240 | 20.7473 ★ |
| 512 | 1.8662 ★ | 20.6733 |
| 1024 | 0.3928 | 11.8723 |
| 2048 | 0.5943 ★ | 12.1156 |

## E1 · Square GEMM

Revision `30ffb53`, same VM and flags as M1. Values show GFLOP/s and percent of measured single-thread FMA. NumPy 2.5.5 uses OpenBLAS with one thread. [Timings](results/e1.csv) · [Tile sweep](results/tiles.csv)

| n | V1 | V2 | V3 | V4 | V5 | NumPy |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3.91 (5%) | 3.94 (5%) | 2.75 (3%) | 2.71 (3%) | 5.99 (7%) | 1.34 (2%) |
| 16 | 4.79 (6%) | 10.49 (12%) | 2.18 (3%) | 8.75 (10%) | 23.95 (28%) | 9.98 (12%) |
| 32 | 4.87 (6%) | 18.58 (22%) | 3.06 (4%) | 9.35 (11%) | 49.61 (58%) | 50.57 (60%) |
| 64 | 4.38 (5%) | 22.91 (27%) | 3.29 (4%) | 11.74 (14%) | 70.70 (83%) | 143.29 (169%) |
| 128 | 2.39 (3%) | 21.33 (25%) | 3.09 (4%) | 8.13 (10%) | 81.00 (95%) | 158.56 (187%) |
| 256 | 1.81 (2%) | 19.04 (22%) | 2.70 (3%) | 8.73 (10%) | 80.62 (95%) | 193.27 (227%) |
| 512 | 1.59 (2%) | 16.35 (19%) | 2.05 (2%) | 9.37 (11%) | 50.80 (60%) | 166.02 (195%) |

![Measured roofline](roofline.png)

The winning 256-square V5 sweep used MC/KC/NC 64/64/128 and MR/NR
6/16. V3/V4 lost to V2 across this sweep. Keep them opt-in. AVX2 V5
won over V2 from 8 through 512. Smaller and irregular cases require
separate evidence. OpenBLAS can exceed the noisy AVX2 probe because its
kernel and available instruction set differ. This roof is a reference
for our kernel. Theoretical peak is NOT MEASURED because host frequency
and execution resources are hidden by the VM.

## E2–E5 · MLP memory and execution

Revision `fc77bf9`, one thread, same host, GCC and release flags. MLP
64 → 128 → 16 with bias and hidden ReLU. [Allocation replay](results/alloc.csv)
uses 501 iterations and one warmup. [Inference](results/mlp.csv) uses five
warmups and 51 iterations including Python calls. Packing is a single setup
sample per model. CV above 5% after retry is common. Read small differences
as inconclusive.

| Study | Baseline | Variant | Interpretation |
|---|---|---|---|
| E2 batch 8 | System 4 calls, 0.256 µs | Pool 4 calls, 0.466 µs, peak external fragmentation 50% | First-fit pooling lost. System CV 1282% |
| E2 arena | 4 allocations per inference | 1 persistent block, 0.019 µs bump/reset | Excludes block creation and planning |
| E3 batch 8 | Real system allocation peak 8192 B (0.0078125 MiB) | Planned 8192 B, raw and aligned lower bounds 8192 B | 100% utilization, no padding or heap scratch |
| E4 prepacked batch 8 | 5 nodes, 4.512 µs | 2 nodes, 4.172 µs | Arena 4096 B (0.00390625 MiB) |
| E5 fused batch 8 | Pack per call 8.474 µs | Prepacked 4.172 µs, setup 8.299 µs | Strong gain, noisy baseline |
| E5 fused batch 1 | 4.171 µs | 4.216 µs | V2 skips packed data. No gain |

No reuse would reserve 12800 B (0.01221 MiB) for the four intermediates.
Fusion removes three materializations, saving 17408 logical bytes of
writes plus subsequent reads at batch 8. This is logical traffic, not a
hardware counter. Packing improved measured medians from batch 8 onward.
Allocation latency excludes the untimed real computation used to obtain
peak payload. The free-list reserves 12288 B. Stack panel storage and
persistent weights are outside activation accounting.

## E6 · OpenMP V6

Revision `2300594`, [scaling CSV](results/v6.csv), 11 trials per setting.
At 512, one, two and three threads achieved 72.74, 130.24 and 119.19
GFLOP/s. Speedups were 1, 1.79 and 1.64, efficiencies 100%, 90% and 55%.
Three threads exceeded the guest quota and had 126% CV. At 64 there was
only one row block and additional threads lost. Use one thread by default.

## E7 · One-thread CPU inference

Revision `a30ee51`, Python 3.12, torch 2.15.0+cpu, NumPy 2.5.5, same VM
and compiler. Each pair uses the same seeded model and input. Five warmups,
51 timed trials in inference mode, one retry above 5% CV. AstraRT uses
fusion and prepacked weights. Timing includes Python dispatch and output
creation. RSS is process high-water memory including imports, model creation
and, for AstraRT, export and validation. It cannot isolate runtime memory.

| Model | Engine | Median µs | p95 µs | CV % | Peak RSS KiB |
|---|---|---:|---:|---:|---:|
| MLP 8×64 | Torch | 10.894 | 15.463 | 190.09 | 248696 |
| MLP 8×64 | AstraRT | 4.293 | 36.014 | 215.39 | 284216 |
| Transformer 2×128×256 | Torch | 5319.196 | 7081.756 | 15.69 | 269160 |
| Transformer 2×128×256 | AstraRT | 9300.201 | 13104.766 | 12.91 | 310744 |

[First run](results/e7_first.csv) · [Repeat shown above](results/e7.csv).
Both runs had lower MLP median and higher transformer median for AstraRT.
MLP tails varied enough to reverse the p95 ranking. Avoid general speedup
claims. The transformer arena took 2457600 B (2.34375 MiB), including
98304 B (0.09375 MiB) scratch. Weight packing took 1166 µs once. A separate
profile sampled 180 µs gathering the two attention operands, excluding
internal kernel panel packing. ONNX Runtime was absent, so that comparison
is NOT MEASURED.

## v2A · Prefill and cached decode

[Raw CSV](results/v2a/gpt.csv) · [Hardware probes](results/v2a/host.json) · [All retained samples](results/v2a) · [Runtime guide](V2A.md)

Run `make bench-gpt` after the README setup. Revision `26796e3`, Linux
x86-64, GCC 14.2 release (-O3 -DNDEBUG), one thread on a shared Xeon
Platinum 8573C VM. Three exposed CPUs, two-CPU quota. Seed 42, FP32,
vocabulary 256, context 64. Prefill times 32 IDs and one vocabulary
projection. Decode measures 16 successive single-token calls after a
fresh untimed prefill. Both include Python binding overhead and output
creation. Loading, model export, tokenization, sampling and comparison
with PyTorch are outside timing.

| Width / layers / heads | Phase | Median ms per trial | p95 ms | CV | Tokens/s |
|---|---|---:|---:|---:|---:|
| 128 / 2 / 4 | Prefill | 0.713 | 0.821 | 5.81% | 44,901.76 |
| 128 / 2 / 4 | Decode | 1.218 | 1.674 | 14.14% | 13,140.56 |
| 896 / 8 / 14 | Prefill | 189.732 | 316.947 | 17.92% | 168.66 |
| 896 / 8 / 14 | Decode | 431.087 | 459.058 | 5.55% | 37.12 |

Three warmups and eleven timed trials per phase. All exceeded 5% population
CV and were repeated once. The table reports the second distribution.
Nearest-rank p95 equals the maximum here. Each model used the same input
stream for torch and AstraRT. All 17 next-token logit vectors per model
passed atol 1e-5 and rtol 1e-4 against full-prefix PyTorch. Maximum absolute
errors were 6.09e-7 and 4.30e-6 respectively, rounded up.

### Why decode slows down

![Roofline for one sequence](results/v2a/roofline.png)

The larger model streams 308281344 B (294 MiB) of projection matrices
per decode step, exceeding 260 MiB of reported L3. Its persistent K/V
allocation is 3670016 B (3.5 MiB) and workspace is 1835008 B (1.75 MiB).
The smaller model uses 131072 B (0.125 MiB) and 262144 B (0.25 MiB)
respectively. One attention head needs at most 32 temporary scores.

The measured AVX2 FMA reference was 94.122 GFLOP/s and the triad probe
12.679 GB/s. Their ridge point is 7.42 FLOP/B. At 0.50 FLOP/B, the
large model's decode achieved 5.78 GFLOP/s against a bandwidth roof of
6.34 GFLOP/s. This is consistent with memory-bound decode. Prefill reuses
weights across positions, reaching 15.91 FLOP/B and 26.08 GFLOP/s.

The model counts two operations per multiply-add in dense projections,
the final vocabulary projection and both products per causal attention
pair. Logical bytes include one FP32 read of projection weights per
invocation and the active K/V payload. Prefill assumes reuse of its K/V
rows. The model excludes normalization, nonlinearities, packing and
temporary traffic. No DRAM performance counters were collected. Tiny
weights can stay cached, so their logical bandwidth can exceed the triad
probe. These results apply to this VM and workload.

At this context length, projection reads dominate. Paging would address
unused reserved KV space for mixed lengths. These data do not establish
a latency benefit for paging.

## v2B · Mixed-length KV storage

[Measurements](results/v2b/paging.csv) · [Timing samples](results/v2b/samples.json) · [Lifecycle guide](V2B.md)

Run `make bench-paged` after the README setup. Revision `ea10970`, same
Xeon Platinum 8573C VM as v2A, GCC 14.2 release (-O3 -DNDEBUG), one thread.
The seed-42 FP32 GPT has two layers, width 64, four heads, vocabulary 256
and a 128-token limit. Each live token needs 1024 KV bytes.

Eight sequences finish at lengths 8, 12, 16, 24, 40, 56, 88 and 120.
Each prompt starts four tokens short and grows in round-robin order.
Free alternating sequences, replace those four, grow them again and free
everything. The control uses eight full 128-token sequences. A validation
replay compares all 60 output vectors per case and block size against v2A
and checks ownership, tail accounting and complete reclamation.

| Workload | Block tokens | Reserved KiB | Unused tails KiB | Free KiB | Median ms | p95 ms | CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed v2A | — | 1024 | 660 | 0 | 9.60 | 13.53 | 19.62% |
| Mixed v2B | 4 | 512 | 0 | 148 | 8.70 | 12.21 | 18.31% |
| Mixed v2B | 8 | 512 | 4 | 144 | 8.46 | 10.34 | 11.66% |
| Mixed v2B | 16 | 512 | 52 | 96 | 8.18 | 10.59 | 11.74% |
| Mixed v2B | 32 | 512 | 116 | 32 | 8.55 | 10.83 | 11.56% |
| Full v2A | — | 1024 | 0 | 0 | 22.25 | 28.50 | 22.58% |
| Full v2B | 4 | 1024 | 0 | 0 | 24.37 | 29.83 | 16.46% |
| Full v2B | 8 | 1024 | 0 | 0 | 24.89 | 32.43 | 13.23% |
| Full v2B | 16 | 1024 | 0 | 0 | 25.24 | 32.08 | 11.54% |
| Full v2B | 32 | 1024 | 0 | 0 | 25.00 | 30.84 | 40.44% |

**Mixed-length result.** v2B served the same eight sequences within a
fixed 524288 B (0.5 MiB) budget. v2A reserved 1048576 B (1 MiB). Both
held 372736 B (364 KiB) of useful KV at peak. The budget is explicitly
configured. The pool does not shrink its backing allocation automatically.
With 16-token pages, 26 of 32 blocks were occupied. Tail waste was
52 / 416 = 12.5% of occupied capacity. Six complete blocks were available
for another sequence. The four-token case benefits from aligned lengths.

At full context paging saved no memory and increased median latency in
every tested configuration. Smaller pages permit tighter packing but
increase table size. Compare the KV payload only. Model weights, activation
workspace, metadata, allocator overhead and RSS are excluded. v2A uses
eight initialized decoders while v2B shares one weight set and workspace.
This can change cache behavior.

Each timed trial includes the complete replay and Python calls, excluding
checkpoint loading, construction, validation and sampling. Three warmups
preceded 21 trials. All configurations exceeded 5% population CV and were
retried once. The table uses the second run and nearest-rank p95.
The timing differences are workload-specific and noisy.

## v3 projection precision

Run `make bench-precision` at revision `8949c97`. See the [format guide](V3.md),
[host and calibration](results/v3/host.json), [timings](results/v3/timing.csv),
[trial samples](results/v3/samples.json) and [errors](results/v3/accuracy.csv).

On one Xeon Platinum 8573C VM thread, the 8-layer, width-896 GPT with 14
heads decoded fastest with INT8. FP32 processed prompts fastest. Median
rates cover 32 prompt tokens or 16 subsequent teacher-forced decode steps
through the bindings. Decode excludes prefill. Both exclude loading and
tokenization. Each measurement used three warmups and 11 trials with one
retry for a coefficient of variation above 5%.

| Mode | Projection MiB | Prefill tokens/s | Decode tokens/s | Decode speedup | FP32 / mode logical decode bytes | Decode CV |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 294 | 189.78 | 37.33 | 1.00× | 1.00× | 4.3% |
| FP16 | 147 | 136.60 | 88.93 | 2.38× | 1.98× | 14.1% |
| BF16 | 147 | 137.06 | 77.36 | 2.07× | 1.98× | 47.3% |
| INT8 | 73.75 | 143.68 | 115.11 | 3.08× | 3.87× | 10.5% |

All three compressed decode runs remained noisy after retry. BF16's worst
16-step trial took 585 ms against a 207 ms median. Treat the rankings as
provisional. Conversion also raised observed load time from 449 ms to
870–988 ms in one load per mode. Short requests may lose time overall.

The bandwidth model assumes the same effective bandwidth in every mode.
It substitutes stored projection bytes including scales in the v2A estimate,
keeping KV and logits in FP32. Calibration measured 12.635 GB/s triad and
97.924 GFLOP/s single-thread FMA. The model predicts 6.32 GFLOP/s for
FP32 decode and 24.43 for INT8. Measured rates were 5.81 and 17.93.
INT8 widening and scaling cost instructions. The half-width formats
exceeded their predicted ratios. Their matrices fit within the reported
260 MiB L3 and the compressed kernels use a different SIMD loop. Neither
cache residency nor actual DRAM traffic was measured. For prefill, reuse
across prompt rows raises arithmetic intensity into the compute-bound
region. Repeated tile conversion can outweigh the smaller weight reads.

On the 2-layer, width-128 model, FP32 already fits in cache. FP16, BF16 and
INT8 achieved 1.67×, 1.42× and 1.38× decode speedups against byte ratios of
1.79×, 1.79× and 2.90×. All three also slowed prefill on this model.

### Numerical drift on the larger model

| Mode | Perplexity | Mean absolute logit error | Max absolute error | RMSE | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| FP32 | 305.656 | 0 | 0 | 0 | 17/17 |
| FP16 | 305.651 | 0.000324 | 0.001611 | 0.000419 | 17/17 |
| BF16 | 305.463 | 0.002463 | 0.012594 | 0.003079 | 17/17 |
| INT8 | 306.569 | 0.011432 | 0.049503 | 0.014232 | 17/17 |

Each model uses seed 42, random weights, a 256-token vocabulary and a
64-token context. FP32 logits were checked against PyTorch. Errors compare
each mode with FP32 at the same 17 target positions. This short synthetic
test measures numerical drift only. Evaluate a trained checkpoint on
held-out text before drawing conclusions about language quality.

## v4 concurrent serving

Run `make bench-serving` at revision `e34cc7a`. See the
[method](METHODOLOGY.md#v4-serving-and-graph-concurrency),
[host](results/v4/host.json), [CSV](results/v4/timing.csv) and
[all trials](results/v4/samples.json). GCC 14.2 used `-O3 -DNDEBUG` on a
Xeon Platinum 8573C Linux VM with three visible CPUs and two CPUs of quota.
No pinning. The release runtime used AVX2, FMA and F16C.

### Greedy generation

One compute worker served 32 simultaneous outstanding slots. Each burst
submitted 32 prompts of 4–12 tokens and requested 8–16 generated tokens
each, 374 generated tokens in total. The seeded INT8 GPT had two layers,
width 128, four heads, vocabulary 256 and context 64. The pool held 128
blocks of eight tokens. All runs produced identical token IDs across
batch sizes. Each reached its configured maximum decode batch.

| Max batch | Tokens/s | Request p50 ms | Request p95 ms | Burst median ms | Burst p95 ms | Burst CV |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9,833 | 19.94 | 38.94 | 38.03 | 46.90 | 12.8% |
| 2 | 12,202 | 16.66 | 30.96 | 30.65 | 34.53 | 7.6% |
| 4 | 14,814 | 14.49 | 26.24 | 25.25 | 29.44 | 7.7% |
| 8 | 14,991 | 17.66 | 31.72 | 24.95 | 37.11 | 18.8% |
| 16 | 14,414 | 20.95 | 31.86 | 25.95 | 35.09 | 13.8% |

![Serving throughput and latency by batch](results/v4/serving.png)

Batch four improved median throughput by 51% over batch one and had the
lowest observed request p95. The compressed kernel reuses widened weights
across four rows. Increasing the cap further still leaves prompt prefill
serial and can delay early requests while new prompts run. Every setting
exceeded 5% CV after retry. The small throughput gap between four and
eight is inconclusive. These are local burst measurements with queueing,
excluding loading, tokenization and network transport. The model and
workload differ from the v3 stream test.

### Independent graph branches

Two prepacked linear layers each multiply a 128×512 input by a 512×512
matrix. Add joins the outputs. Both configurations used one thread per
operation. After three warmups and one retry, 101 calls gave the following
results. All output arrays matched exactly.

| Workers | Median ms | p95 ms | CV |
|---:|---:|---:|---:|
| 1 synchronous | 1.658 | 2.837 | 26.0% |
| 2 queued | 1.620 | 2.946 | 29.6% |

The median difference is small compared with variability and p95 rose.
This study shows no clear advantage for two workers. Queue synchronization
and a serial join limit the possible savings. Keep synchronous execution
as the default.

## v5 emulated placement

Run `make bench-emulation` at revision `1abf7cd`. See the
[guide](V5.md), [method](METHODOLOGY.md#v5-emulated-placement),
[host](results/v5/host.json), [calibration](results/v5/calibration.csv),
[model](results/v5/model.json), [placement CSV](results/v5/placements.csv),
[MAPE](results/v5/mape_pct.json) and [raw trials](results/v5/trials.jsonl).

This study compares CPU execution policies on a Linux Xeon Platinum 8573C
VM with three visible CPUs and two CPUs of quota. GCC 14.2 used
`-O3 -DNDEBUG`, AVX2 and FMA. Host (H) uses one inline thread. Device (D)
is a CPU emulation with two compute threads, a private queue and separate
allocations. A real copy is paced to at most 4 decimal GB/s. The fitted
transfer cost was 0.25015 ns/byte. Results include the different thread
counts and shared physical caches. They provide no evidence of real
accelerator performance.

### Measured emulated latency

Median native microseconds for each route, with p95 and CV for the
selected route. Alternating begins on H. The final column is the modeled
median for the selection. All other latency columns are measured.

| Chain | Host | Device | Alternating | Choice | Selected | p95 | CV | Modeled |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Small | 13.1 | 160.5 | 105.1 | HHH | 13.1 | 15.7 | 10.1% | 12.9 |
| Narrow | 98.2 | 266.3 | 214.6 | HHH | 98.2 | 136.1 | 21.4% | 105.9 |
| Wide | 3494.9 | 2286.7 | 3079.9 | DDD | 2286.7 | 4161.1 | 29.4% | 2539.4 |
| Bottleneck | 361.3 | 772.1 | 523.1 | HHH | 361.3 | 520.3 | 25.7% | 323.1 |
| Mixed | 3399.1 | 4842.2 | 4081.1 | HHDDDHH | 4842.7 | 7002.5 | 40.9% | 2326.1 |
| Deep | 8557.5 | 5818.9 | 7957.9 | DDDDDD | 5818.9 | 10021.1 | 30.2% | 5770.9 |

![Measured emulated times compared with predictions and all-host execution](results/v5/placement.png)

The planner selected the best measured fixed policy on five of six
chains. The all-host to selected latency ratios were 1.53× on wide and
1.47× on deep. On mixed, the model moved the three central operations
to D. It underestimated that route by 52%, and measured latency was
42% higher than all-host. The model assumes fixed throughput per unit
of work, with no cache-state or contention term. Both routes that used
D for the wide center of mixed throughout were slower than forecast.
The traces do not establish a unique cause. Every case triggered the
retry rule and remained noisy. Automatic placement stays experimental.

### Held-out prediction error

A split check rejected an initial overlapping shape. The final wide
network uses hidden width 704. Calibration restarted from scratch before
evaluation. The final split has 24 single-layer calibration shapes and
six held-out chains, with no matching (M,K,N) triple across sets. Each
uses linear layers with biases. The CSV records batch rows and ordered
widths. Every warmup and timed result passed the PyTorch comparison.

Mean absolute percentage error was **17.07% across 19 distinct chain and
route pairs**. By policy it was 10.10% for H, 13.94% for D, 21.37% for
alternating and 13.90% for selected. When two policies chose the same
route they shared one timing sample set. The planner minimizes modeled
cost exactly within its assumptions. The mixed case shows why a measured
comparison against fixed policies is still essential.

## Release CPU comparisons

Revision `fdf538a` · [Procedure](METHODOLOGY.md#release-comparisons) ·
[Machine and versions](results/release/host.json) ·
[Timings, variability and errors](results/release/timing.csv) ·
[All trials](results/release/samples.json)

Linux Xeon Platinum 8573C VM, three visible vCPUs, two CPUs of quota,
one compute thread per engine. GCC 14.2 used `-O3 -DNDEBUG`. The Eigen
adapter used AVX2 and FMA. The pinned llama.cpp b6500 build used its
x86 AVX2 backend with OpenMP disabled. PyTorch 2.15.0+cpu and ONNX Runtime
1.32.0 used their distributed CPU kernels. The host also exposes AVX-512.
RAPL counters, turbo and frequency governor were unavailable. Five
warmups preceded 51 rotated trials. Every group retried once for noise.
Values below are **median / p95 in microseconds**, including Python calls.

### FP32 linear projection

All four engines use the same input of shape M×512 and the same 512×512
weight matrix, with no bias. Every output matched a float64 NumPy
reference rounded to float32. The largest absolute error was 2.87e-6
or less. AstraRT used a prepacked exported graph, Eigen 3.4.1 used a
row-major product, PyTorch used Linear and ONNX Runtime used Gemm.

| Rows | AstraRT | PyTorch CPU | Eigen | ONNX Runtime |
|---:|---:|---:|---:|---:|
| 1 | 176.5 / 359.6 | 60.2 / 105.4 | 16.9 / 66.5 | 58.0 / 141.1 |
| 32 | 220.4 / 444.4 | 184.3 / 353.9 | 225.5 / 365.9 | 124.5 / 235.3 |
| 256 | 1598.9 / 2286.9 | 897.9 / 1730.2 | 1524.9 / 2297.3 | 769.5 / 1255.4 |

Eigen had the lowest single-row median. ONNX Runtime led the larger
shapes. At 256 rows AstraRT delivered 83.94 GFLOP/s and ONNX Runtime
174.43 GFLOP/s. Final linear timing CV ranged from 16.9% to 144.9%.
Small gaps such as the two 32-row AstraRT and Eigen medians are inconclusive.

### FP32 GPT with cached decoding

The seed-42 GPT has two layers, width 128, four heads, context 64 and
256 byte IDs. The GGUF and AstraRT exports share parameters and tied
output embeddings. The GGUF adds zero bias vectors for the GPT-2 loader.
Both engines return the last-position logits. This measures the complete
decoder with FP32 KV and identical token IDs, excluding sampling and
tokenization. Prefill and decode are separate measurements.

| Phase | AstraRT µs | llama.cpp µs | AstraRT tokens/s | llama.cpp tokens/s |
|---|---:|---:|---:|---:|
| Prefill 32 | 770.1 / 977.4 | 742.8 / 963.2 | 41,555 | 43,082 |
| Decode 16 | 1116.6 / 1714.9 | 1231.6 / 1629.0 | 14,330 | 12,991 |

All 17 top tokens matched PyTorch. Maximum absolute logit errors were
6.09e-7 for AstraRT and 2.94e-4 for llama.cpp, rounded up. GGML's GPT-2
graph uses approximate GELU. The synthetic checkpoint tests numerical
parity only. Decode CV was 122.6% for AstraRT and 14.4% for llama.cpp.
The lower AstraRT decode median came with a higher p95. These data do
not establish a reliable advantage for either decoder.

### What the roofline explains

For an M×K by K×N FP32 product, a single read of X and W and one write of
Y cost 4(MK + KN + MN) bytes for 2MKN operations. With K = N = 512 the
logical intensities at 1, 32 and 256 rows are 0.50, 14.22 and 64 FLOP/byte.
The measured AVX2 FMA reference of 101.61 GFLOP/s divided by the triad
reference of 12.75 GB/s gives a crossover near 7.97 FLOP/byte.

The single-row projection has little weight reuse. AstraRT takes its
small-shape V2 path, which reads transposed weights with a long stride
and ignores the packed copy. This helps explain why preparing a packed
graph alone does little for this case. More rows amortize weight reads
and select the SIMD kernel. Measured throughput climbed from 2.97 to
76.13 to 83.94 GFLOP/s. The one MiB weight matrix can fit in this VM's
reported two MiB L2. The triad estimate assumes streaming traffic and
does not bound cache-resident product rates. Likewise the AVX2 probe
is a reference for AstraRT and does not constrain wider library kernels.

The same distinction matters across milestones. The larger v3 decoder
benefited from fewer weight bytes but paid conversion costs in prefill.
The v4 server increased reuse with multiple sequences. The v5 placement
experiment showed how transfers and synchronization can consume compute
savings. A next optimization worth testing is a dedicated row-major
matrix-vector path for transposed single-row projections.
