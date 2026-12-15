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
