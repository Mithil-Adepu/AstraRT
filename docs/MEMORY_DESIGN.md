# Memory design

The planner separates three address spaces.

| Space | Owner | Lifetime |
|---|---|---|
| 0 | Executor | One aligned block containing activations then scratch |
| 1 | WeightStore | Read-only mapping, folded constants and optional packed panels |
| 2 | Caller | Bound for one run, optionally staged for positive strided I/O |

## Placement

1. Scan producers and consumers. An activation is live through its last
   consumer inclusively. Views extend the base lifetime. Only exclusive
   elementwise activation chains qualify for in-place reuse.
2. Round payloads to 64 bytes. Place larger ranges first, breaking ties by
   birth. Scan intersecting lifetimes in offset order and choose the smallest
   fitting gap. Fall back to the end. This heuristic has no optimality guarantee.
3. Compute simultaneous raw and aligned payload peaks. Reserve the maximum
   per-node scratch requirement after the activation region. MatMul reserves
   one pair of matrices regardless of batch count.
4. Independently reconstruct roots and walk backwards with a live set.
   Reject unaligned handles, out-of-bounds offsets, overlapping live ranges,
   incorrect aliases and insufficient scratch before running.

## Accounting

For the recorded transformer, activation peak and both lower bounds were
2359296 bytes (2.25 MiB), yielding 100% activation utilization with no
alignment padding. Scratch adds 98304 bytes (0.09375 MiB). Weights,
caller buffers, profiling snapshots and stack tiles are separate.
Blocked GEMM uses up to 128 KiB of fixed panel and accumulation arrays per
active worker. Allow normal thread stacks. Optional snapshots can be much
larger than the arena because each node retains a copy.

The allocation test arms global C++ new and new[] hooks only around run,
including a positive control. Native fixture tests exercise both models
with profiling enabled. This does not instrument every libc call, OpenMP
internals, Python array construction or debug file serialization.

The benchmark pool splits address-ordered gaps and coalesces adjacent frees.
External fragmentation is one minus the largest free gap divided by total
free bytes. The arena uses utilization instead. See [E2–E3](BENCHMARKS.md).
