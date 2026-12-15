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
