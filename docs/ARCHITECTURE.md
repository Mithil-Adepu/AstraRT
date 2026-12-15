# Execution architecture

AstraRT separates Python model capture from native inference. The C++ runtime
links no PyTorch library. Python runs FX shape propagation with the supplied
example and records fixed shapes. Unknown operations are export errors.

```mermaid
flowchart LR
  A[PyTorch module] --> B[FX and ShapeProp]
  B --> C[graph.json]
  B --> D[weights.bin]
  C --> E[SSA and shape validation]
  D --> F[mmap and CRC]
  E --> G[Fold constants and fuse epilogues]
  F --> G
  G --> H[Lifetime planner]
  H --> I[Executor]
  I --> J[CPU kernels]
  I --> K[Optional trace and snapshots]
```

## Loading

Tensor and node IDs are dense and local to one graph. Input and weight IDs are
ready before node zero. Each node consumes only ready IDs and creates one fresh
ID. The loader checks typed attributes, ranks, strides, broadcast suffixes and
output shapes. A request for nonzero GEMM beta fails before execution.
The binary layout and header types are in [the design log](DESIGN_DECISIONS.md).
Keep the mapped file unchanged during use. CRC checks detect accidental damage.
Use trusted model artifacts.

The Python loader applies constant Add/ReLU folding and reverse dead-code
elimination. With fusion enabled it absorbs a single-use weight bias and
activation into GEMM before compacting IDs and revalidating. The raw mapping
remains live while packed B panels exist. Native clients call optimize
explicitly before Executor::create.

## Inference

One executor owns one mutable arena. Bind external pointers for one call only.
Run nodes synchronously in topological order. A transpose permutes strides.
A reshape requires contiguous input. Contiguous is an explicit graph node.
Attention gathers one pair of operand matrices at a time before GEMM.
A caller may request OpenMP inside dense GEMM. Batched attention remains
single threaded. Do not share an executor across concurrent calls.

| Kernel | Purpose |
|---|---|
| V1 | Scalar correctness reference |
| V2 | Row accumulators and contiguous inner loop |
| V3 | Cache blocking |
| V4 | Packed A and B panels |
| V5 | AVX2/FMA microtiles with scalar edges and portable fallback |
| V6 | OpenMP over disjoint M blocks |

Dispatch tests AVX2 and FMA support at runtime. The AVX2 source alone gets
ISA flags. The smallest winning V5 square in E1 was 8. The current heuristic
uses V5 when all three dimensions reach 8 on AVX2 and V2 otherwise. Rectangular
crossovers may differ. V3 and V4 lost the sweep. V6 requires an explicit
thread request. ASTRA_FORCE_ISA=scalar exercises the portable path. AVX-512
is optional and currently falls back to the best implemented kernel.

## Observability

Enable profile to store times and logical traffic for the latest run, then
call native.trace with a file path. Open the JSON in Perfetto. View nodes
have zero logical traffic. MatMul pack_ns counts gathering strided operands.
Enable capture separately to copy each node output before reuse. Save
native.activations() with numpy.savez. Disable both options for timings.
