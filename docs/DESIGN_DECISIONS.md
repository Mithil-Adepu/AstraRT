# Engineering log

## 2026-12-15 · M1
Inspection found a preliminary owning tensor and two-slot session. These conflict
with D7 and D9. Retire them in favor of non-owning views and planned offsets.
The public specification omits the personal owner line. Build with GCC, CMake,
Ninja and GoogleTest. Establish CI, test core contracts, characterize the host,
freeze methodology, implement allocators and reference ops, then measure V1/V2.

## 2026-12-15 · M2
Inspected V1/V2 and hw.json. GCC supports per-file AVX2/FMA, NumPy includes
OpenBLAS. Add bounded blocking, packed panels, a dispatched microkernel and
a cache-driven sweep. R1 forbids reading partial sums back from C. Keep a
private accumulator tile across K panels, which moves the ic loop outside pc.
Report register and stack tile limits separately from heap scratch.

## 2026-12-15 · M3
Reviewed the core and reference kernels. Use FX, NumPy, pybind11,
nlohmann_json and POSIX mmap. Build the exporter and wire checks first,
then validate SSA and shapes, bind execution and compare MLP outputs.
Resolve the example offset ambiguity by using absolute file offsets after
the header. Little-endian header is <4sIIII with marker 0x01020304, dtype
1 and weight count. Each record is <IQQI. Node descriptors live in core
so backends need no graph dependency.

## 2026-12-15 · M4
The M3 executor allocates per activation. Keep a comparison path, plan
inclusive lifetimes, verify with reverse liveness, then add prepacking,
SSA fusion and an OpenMP sweep. Use existing zlib, pybind and OpenMP.
Allow in-place writes only on exclusive non-view activation chains.

## 2026-12-15 · M5
Reviewed graph shape checks, CPU dispatch, FX lowering and runtime storage.
Extend each in lockstep for normalization, activation and attention. Validate
unit and benchmark configurations, capture per-node timings and activations,
then run E7. No new runtime dependencies. Keep per-call strided matrix
packing in planned scratch and account for its cost separately.

## 2026-12-15 · Review outcomes and deviations

| Proposal | Challenge | Implementation |
|---|---|---|
| Owning tensor objects and two buffers | Branches and views outlive a simple chain | Non-owning views and lifetime-based offsets |
| General GEMM beta | Reads uninitialized output | Reject nonzero beta, retain partial sums in bounded tiles |
| Silent layout conversions | Hidden memory traffic | Explicit Contiguous nodes and strided MatMul gathering |
| Fusion by annotation | Leaves stale SSA producers | Rewrite output IDs, compact tensors and revalidate |
| Global native flags | Can execute unavailable instructions | Isolate AVX2 and fall back to portable code |
| Assume packing wins | V4 lagged V2 throughout E1 | Leave V3/V4 selectable, dispatch V5 by measured AVX2 geometry |
| Thread scaling from core count | VM quota and noisy tails | Single-thread default, V6 opt-in |
| Unconditional prepack and fusion | Batch 1 did not improve | Expose both flags, enable in the demo and E7 |
| Pool for static activations | Lifetimes known before inference | Arena for execution, address-ordered first-fit pool for the comparison |

The pool uses ordered gaps instead of separate size classes. The packed B
layout stores full K strips per column panel. PackSpec.NR denotes this
panel width, distinct from the register tile width. MatMul scratch dimensions
are resolved by the executor, where tensor shapes are available, and merged
with the backend requirement. The CPU backend switches on the op enum.
The profiler attaches an event to each scope to avoid global mutable state.
The optimizer and diagnostics use the Python loader as the orchestration
layer. Names and includes are consolidated around module boundaries.
The TSan job is advisory because the GNU OpenMP runtime is uninstrumented.
It runs with a one-thread limit, so it does not certify parallel race freedom.

## 2026-12-15 · v4 concurrency

The reserved ExecCtx queue hook now points at the executing command queue
or is null for synchronous work. ExecOpts adds a trailing inter_op count
defaulting to one. Rebuild C++ clients after this layout change. Parallel
workers need separate scratch because the v1 planner sizes scratch for one
node. Keep the original arena and add private worker storage only on opt-in.

For batched FP32 decode, retain the serial GEMM reduction order even at
eight or more rows. Switching to packed prefill kernels there can change
rounding and greedy choices. The compressed kernels already widen weights
across up to four rows with the same per-row reduction order.
