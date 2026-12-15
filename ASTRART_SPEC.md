# AstraRT: Build Specification (v1 frozen, v2-v5 roadmap)

> **Audience:** an autonomous coding agent (Codex). Everything needed to build v1 is in this file.
> **Status:** v1 architecture is FROZEN after a two-agent design review. Do not redesign it. Implement it.

---

## 0. Rules for the coding agent (read first)

1. **Follow this spec.** The interfaces in section 5 are frozen. If you believe one must change, make the smallest change, record it in `docs/DESIGN_DECISIONS.md` (date, what, why, what you observed that forced it), and continue. Do not silently deviate.
2. **Work milestone by milestone** (section 13). One milestone = one or more small commits. Every milestone ends with: build green, tests green, sanitizers clean, exit criteria met.
3. **Tests before or with code.** No operator, allocator or planner function lands without tests.
4. **Never fabricate numbers.** Benchmark results in docs come only from actually running the benchmarks on the actual machine. If you cannot run something in your environment, write `NOT MEASURED` and tell the user the exact command to run.
5. **An optimization that does not beat its baseline does not ship as default.** A null or negative result is reported honestly in `docs/BENCHMARKS.md`.
6. **Simulated or emulated results are never called hardware speedups.** (Relevant from v5.)
7. **Do not add features** outside the current milestone. v2-v5 (section 14) are NOT to be started until the user says the v1 gate has passed.
8. **Language/tooling:** C++17 (not C++20; no `std::span`), CMake >= 3.20, Python >= 3.9 for tooling. Linux is the primary target (WSL2 acceptable). Keep code portable where cheap, but do not spend effort on macOS/Windows in v1.
9. **Style:** `-Wall -Wextra -Werror` for project code. No exceptions thrown from core hot paths; see error model (section 5.1). Prefer `int main()` style in standalone C++ tools/benchmarks.
10. **Ask the user** only for things you cannot determine: their machine specs (use the `hwchar` tool output), or a decision this spec marks as "user decides."

---

## 0.5 Revision 1 (AUTHORITATIVE: supersedes any conflicting text elsewhere in this file)

**R0. Narrative.** AstraRT is an **inference-systems project, not a model-implementation project.** Its engineering contributions are: (1) memory lifetime analysis and arena planning, (2) cache-aware compute optimization, (3) hardware-dependent kernel dispatch, (4) graph execution and fusion, (5) numerical correctness and performance measurement, (6) later: dynamic KV management and heterogeneous execution. Spend effort on runtime engineering, not on sophisticated neural networks.

**R1. GEMM output semantics.** `C` is **output-only**: fully overwritten, never read. `beta` is kept as an exported attribute for forward compatibility but **must be 0.0 in v1** (`validate()` rejects otherwise). `alpha` is explicit (normally 1.0). Accumulation happens in registers; C is written once (epilogue applied before the store).

**R2. Batched matmul, views, and the one sanctioned copy.** New ops (extend the `Op` enum accordingly):

| Op | Inputs -> Outputs | Attributes | Semantics |
|---|---|---|---|
| `MatMul` | A[..., M, K], B[..., K, N] (or B[..., N, K] if `transB`) -> C[..., M, N] | `transA` (bool, must be false in v1), `transB` (bool), `alpha` (double) | Rank 2..4. **Leading batch dims must be equal; no broadcasting.** Implemented as a loop over the flattened batch calling the GEMM kernel. Operands may be non-contiguous (packing reads strided data). B is usually an *activation* here (attention), so it is packed per call; report this cost separately. `alpha` carries the `1/sqrt(d_head)` scale. |
| `Reshape` | X -> Y | `shape` (int64 list) | **View.** Input must be contiguous. Output aliases the input handle. |
| `Transpose` | X -> Y | `perm` (int64 list) | **View.** Strides permuted, no data movement. |
| `Contiguous` | X -> Y | none | **Explicit materializing copy.** The only sanctioned copy op; output is a new planned activation; shows up in the profiler. The exporter inserts it where a non-contiguous tensor feeds an op that requires contiguity. |

- `Gemm` (2-D, weight `B` prepacked) requires contiguous `A`. `Add`, `Relu`, `Gelu`, `Softmax`, `LayerNorm` require contiguous inputs; if a non-contiguous view reaches them, `load` fails with `UnsupportedOp` (the exporter must have inserted `Contiguous`).
- Graph outputs must not be views (exporter inserts `Contiguous`).
- Linear layers on `[B,S,D]` flatten to `[B*S,D]` through a `Reshape` view, then `Gemm`.
- **Attention shapes** (per layer): `x[B,S,D] -> Reshape [B,S,H,Dh] -> Transpose perm [0,2,1,3] -> [B,H,S,Dh]` for Q, K, V; `scores = MatMul(Q, K, transB=true, alpha=1/sqrt(Dh))` -> `[B,H,S,S]`; `Add` causal/additive mask `[S,S]`; `Softmax(axis=-1)`; `ctx = MatMul(attn, V)` -> `[B,H,S,Dh]`; `Transpose [0,2,1,3] -> Contiguous -> Reshape [B,S,D]`; output projection `Gemm`.
- **`Add` broadcast rule (clarified):** `Y.shape` must equal a **trailing suffix** of `X.shape` (any number of trailing dims, exact equality). Covers bias `[N]` on `[M,N]` and mask `[S,S]` on `[B,H,S,S]`. Anything else -> `UnsupportedOp`.

**R3. Bias/activation epilogue fusion without breaking SSA.** Optimizer pass, applied after shape inference:
1. Pattern `t1 = Gemm(A, W)` -> `t2 = Add(t1, bias)` where `t1` has exactly one consumer (the Add) and `bias` is a rank-1 Weight `[N]`: rewrite to a single `Gemm` node with `in = [A, W, bias]` and `out = [t2]` (the old output tensor `t1` and the `Add` node are removed). `Epilogue.bias_id` mirrors `in[2]`. Every remaining tensor still has exactly one producer, so SSA holds.
2. Pattern `t2 = Gemm(...)` -> `t3 = Relu|Gelu(t2)` with `t2` single-consumer: set `epi.act`, rewrite `out = [t3]`, remove the activation node.
3. After the pass, **compact tensor ids** (renumber) and re-run `validate()`. The pass must be skippable (`ExecOpts`/optimizer flag) so E4 can compare fused vs unfused.
4. Gelu fusion requires the same `approx` variant in the microkernel epilogue as the standalone op.

**R4. Which tensor kinds get which handle.**

| Kind | `MemoryHandle.space` | `offset` | Resolved by |
|---|---|---|---|
| Activation | 0 (arena) | planner-assigned | arena base + offset |
| Weight | 1 (weights) | `w_off` (raw) | `WeightStore` (raw or packed) |
| Input / Output | 2 (external) | unused (0) | caller-bound pointer per `run()` |

Views alias the base tensor's handle (inherit its space). In-place reuse is never allowed on Input/Output/Weight tensors.

**R5. CPU feature detection and fallback.** Never execute unsupported instructions. Compile SIMD kernels in separate translation units with per-file flags (`-mavx2 -mfma`; AVX-512 behind its own flag), not by building the whole project with `-march=native`. At startup detect features with `__builtin_cpu_supports` (or cpuid) and dispatch: AVX-512 (optional) -> AVX2+FMA -> **portable scalar/auto-vectorized fallback microkernel**. Force-fallback env var `ASTRA_FORCE_ISA=scalar|avx2|avx512` for testing. Tests run every available ISA path against the V1 reference. The `release` preset may use `-march=native` only for the benchmark binary; `release-generic` is the portable build.

**R6. Test schedule correction.** M1 (Week 1) has **no PyTorch dependency**: use C++ scalar-reference tests (optionally numpy-generated golden `.npy` files). Per-op pytest golden tests against torch start in **M3**, when the exporter, loader and bindings exist. (Section 13 is updated to match.)

**R7. `WeightStore` interface.**
```cpp
struct PackSpec { int NR, KC; /* layout parameters supplied by the backend's kernel */ };
struct PackedB  { const float* data; int64_t K, N; int NR, KC; };

class WeightStore {
 public:
  static Result<WeightStore> load(const std::string& weights_path, const Graph&);
  const void*    get(int tensor_id) const;          // raw, 64B-aligned view into the mmap
  Status         prepack(const Graph&, const PackSpec&);   // packs every Weight that is a Gemm B operand
  const PackedB* get_packed(int tensor_id) const;   // nullptr if not packed
  // owns: mmap region + packed buffers (each allocated 64B-aligned); move-only; read-only after prepack()
 private:
  std::vector<const void*>   raw_;     // indexed by tensor id (nullptr if not a weight)
  std::vector<PackedB>       packed_;  // indexed by tensor id (data==nullptr if none)
  /* MmapFile + PackedBuf RAII members */
};
```
Alignment guarantee: the file format aligns every tensor to 64 B and `mmap` returns page-aligned memory, so raw pointers are 64 B-aligned; packed buffers come from the aligned allocator. `create()` calls `prepack` using the `PackSpec` the active backend provides.

**R8. Fixed transformer test configuration** (exporter, tests and benchmarks must all use it):

| Parameter | Bench config | Unit-test config |
|---|---|---|
| Batch `B` | 2 | 1 |
| Sequence `S` | 128 | 8 |
| `d_model` | 256 | 32 |
| Heads `H` | 4 | 2 |
| `d_head` | 64 | 16 |
| FFN dim | 1024 | 64 |

Architecture: **pre-LN**. `x1 = x + Attn(LN1(x))`, `y = x1 + FFN(LN2(x1))`. FFN = `Gemm -> Gelu(erf, approx=0) -> Gemm` with biases. Attention uses a **causal additive mask** `[S,S]` (0 on/below diagonal, large negative above) stored as a constant weight. No dropout. LayerNorm `eps=1e-5`. All weights random-initialized with a fixed seed.

**R9. GEMM dispatch rule.** The dispatch table selects among: V2 for small shapes, V3 for medium, V4/V5 (packed + microkernel) for large; V6 adds threads above a size threshold. **All thresholds come from the E1/E5 benchmark sweep and are stored in a table keyed by ISA/CPU capability. No threshold is assumed before it is measured.**

**R10. Benchmark methodology additions.** Report separately: (a) allocation time vs compute time, (b) weight packing time vs inference time, (c) single-thread vs multi-thread results, (d) memory in both bytes and MiB.

**R11. Per-milestone protocol for the coding agent.** Before starting each milestone: inspect the existing codebase, list dependencies, write a short implementation plan, and list any conflicts with this spec. Implement incrementally (small commits), explain important engineering decisions in commit messages or `DESIGN_DECISIONS.md`, and **never silently change a frozen interface.** Do not generate the whole project in one pass.

---

## 1. Project summary

**AstraRT** is a static-graph, fixed-shape, fp32, CPU inference runtime in C++17, built to show systems-level understanding of how an inference runtime manages memory, execution, and compute.

Pipeline:

```
PyTorch nn.Module
  -> torch.fx symbolic_trace + ShapeProp (Python exporter)
  -> graph.json + weights.bin
  -> C++ loader (validate, re-infer shapes)
  -> optimizer (const-fold, DCE, epilogue-fusion marking)
  -> memory planner (lifetime-based arena)
  -> executor (sequential, zero heap alloc in run())
  -> CpuBackend (packed + SIMD GEMM, OpenMP intra-op)
  cross-cutting: profiler (Chrome trace), validation vs PyTorch, benchmarks, sanitizer CI
```

**The C++ runtime never links PyTorch.**

### 1.1 Why this project (context)

It is aimed at Tsavorite Scalable Intelligence, an AI-compute company whose public materials describe an Omni Processing Unit chiplet combining CPU, GPU, memory and scale-out connectivity, with a software stack (TAOS) supporting PyTorch, vLLM, Triton, HuggingFace, Ray and Kubernetes. AstraRT is a small honest model of the *kind* of problems a hardware company's runtime solves (memory planning, execution, hardware abstraction, profiling). **It does not replicate or claim to mirror any proprietary Tsavorite software.** Do not write "mirrors TAOS" anywhere in the repo.

### 1.2 Goals (v1)

- Run a fixed-shape MLP, then one transformer block, end to end through the runtime.
- Match PyTorch outputs within a stated tolerance.
- Lifetime-based activation arena with measured memory savings vs real `malloc`.
- A GEMM optimization ladder with measured GFLOPS and roofline analysis.
- Profiler with Chrome-trace output.
- ASan/UBSan clean; reproducible benchmarks with a written methodology.

### 1.3 Non-goals (v1)

Dynamic shapes, KV-cache, autoregressive decode, fp16/bf16/int8, training, GPU or any accelerator backend, inter-op parallelism, async execution, distributed execution, Conv2d, ONNX import.

---

## 2. Frozen decision ledger

| # | Decision | Reason |
|---|---|---|
| D1 | Static graph, fixed shapes in v1 | Enables full pre-planning of memory |
| D2 | C++17 core; Python only for export, bindings, validation | Matches resume; keeps runtime torch-free |
| D3 | `torch.fx.symbolic_trace` + `ShapeProp`, op whitelist, hard error on unsupported op | No silent fallbacks |
| D4 | Export = `graph.json` + 64B-aligned `weights.bin` with header + CRC32 (integrity only, not security) | Simple, inspectable, mmap-able |
| D5 | Shape inference done twice (Python at export, C++ at load); must agree | Catches exporter bugs |
| D6 | SSA IR, typed explicit attributes, no implicit defaults | Prevents silent mismatches (e.g. GELU variant) |
| D7 | `Tensor` = non-owning per-run view; planner-owned `MemoryHandle{space,offset}` is authoritative | No refcount overhead on intermediates |
| D8 | `IAllocator` (memory) and `IBackend` (compute) are separate interfaces | Future devices; separation of concerns |
| D9 | One arena block allocated once in `create()`, layout `[activations \| scratch]`, regions 64B-aligned | Zero heap allocs in `run()` |
| D10 | Weights persistent, mmap'd + prepacked at load, outside the arena | Amortizes pack cost; static graph |
| D11 | GEMM ladder: ijk -> ikj -> blocked -> packed -> SIMD microkernel with bias/activation epilogue in registers -> OpenMP | Tiling alone is weak; packing+microkernel is the big jump |
| D12 | Tile sizes derived from CPU info + parameter sweep, never hardcoded constants | CPU-dependent |
| D13 | Baselines: ikj (not ijk) as "fair naive", Eigen/OpenBLAS as ceiling | Avoid straw-man speedups |
| D14 | Single-thread graph executor; OpenMP only inside Gemm; no nested parallelism | Avoids oversubscription, simplifies lifetimes |
| D15 | Planner uses greedy-by-size offset assignment (heuristic; problem is NP-hard); report vs lower bound and vs real malloc | Honest evaluation |
| D16 | Free-list allocator exists as a benchmark baseline in v1 (week 4) but its real justification is dynamic KV lifetimes in v2B | Do not use it for static activations |
| D17 | Correctness metric: `abs(x-y) <= atol + rtol*abs(y)`; expect FP reordering differences, not bitwise equality | Tiling/SIMD/fusion reorder sums |
| D18 | Targets (e.g. "% of peak") are *measured and reported*, never promised in advance | Hardware-dependent |
| D19 | Sanitizers: ASan+UBSan on every push; TSan as a separate job (libomp/Archer or `OMP_NUM_THREADS=1`) | libgomp is uninstrumented -> false positives |
| D20 | No simulator, no inter-op parallelism, no paged KV in v1 | Circular simulator; oversubscription risk; needs dynamic shapes |
| D21 | Memory-bound vs compute-bound is workload-dependent (prefill vs decode), never asserted globally | Technical correctness |

---

## 3. Repository layout

```
astrart/
├── CMakeLists.txt
├── CMakePresets.json
├── README.md
├── AGENTS.md                      # short pointer: "read ASTRART_SPEC.md"
├── ASTRART_SPEC.md                # this file
├── cmake/                         # helper modules
├── include/astra/
│   ├── core/    status.h span.h assert.h dtype.h shape.h tensor.h
│   ├── graph/   graph.h loader.h shape_infer.h optimizer.h
│   ├── memory/  allocator.h planner.h weight_store.h
│   ├── backend/ backend.h cpu_backend.h
│   ├── ops/     ops.h gemm.h
│   ├── runtime/ executor.h
│   └── profiler/ profiler.h
├── src/                           # mirrors include/
├── python/
│   ├── astrart_export/  exporter.py whitelist.py shape_prop.py
│   ├── bindings.cpp               # pybind11 (week 3/5)
│   └── models/  mlp.py transformer_block.py
├── tools/hwchar/                  # hardware characterization
├── bench/                         # gemm_bench, alloc_bench, e2e_bench, harness.h
├── tests/
│   ├── cpp/                       # GoogleTest
│   └── py/                        # pytest golden tests vs torch
├── docs/
│   ├── ARCHITECTURE.md MEMORY_DESIGN.md METHODOLOGY.md
│   ├── BENCHMARKS.md DESIGN_DECISIONS.md
└── .github/workflows/ci.yml
```

Module dependency rules (one-way, enforce in CMake via separate targets):

```
core <- graph <- memory(planner) <- runtime
backend <- core, ops          (backend must NOT include graph/ or planner headers)
memory/planner must NOT include backend headers
profiler <- core
python exporter is standalone (no C++ dependency)
```

---

## 4. Build system, tooling, CI

### 4.1 CMake presets
- `debug`: `-O0 -g`
- `asan-ubsan`: `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`
- `release`: `-O3 -march=native` (document that this binary is non-portable) plus a `release-generic` preset without `-march=native`
- `tsan`: `-fsanitize=thread` (use clang + LLVM libomp if available; otherwise run with `OMP_NUM_THREADS=1`)

### 4.2 Dependencies (FetchContent)
GoogleTest; nlohmann_json (from milestone M3); pybind11 (from M3/M5). Eigen (benchmark-only, optional, behind `ASTRA_BENCH_EIGEN=ON`).

### 4.3 CI (`.github/workflows/ci.yml`)
- On push/PR: configure + build + `ctest` for `asan-ubsan` and `release`.
- Python tests (`pytest`) once the exporter exists.
- TSan job added in M4 (allowed to be non-blocking if libomp issues arise; record why).
- Performance benchmarks are **not** gating CI (noisy); they run via `make bench` locally.

### 4.4 Assertions
- `ASTRA_ASSERT(cond)`: **always on, aborts in every build configuration** (never compiled out by NDEBUG).
- `ASTRA_DCHECK(cond)`: debug-only, for hot loops.
- Critical invariants (bounds, alignment, SSA) use `ASTRA_ASSERT` or `Status`, never `DCHECK`.

---

## 5. Frozen interfaces

These are the contracts. Names may be adapted minimally; semantics may not.

### 5.1 Error model (`core/status.h`)

```cpp
enum class Code { Ok, BadFormat, BadVersion, BadCrc, ShapeMismatch,
                  UnsupportedOp, OOM, Internal };

struct Status {
  Code code = Code::Ok;
  std::string msg;                 // empty on success -> Status::ok() path never allocates
  bool ok() const { return code == Code::Ok; }
};

// Move-only-friendly; no default constructor for T.
template <class T> class Result {
 public:
  static Result ok(T&& v);
  static Result err(Status s);
  bool ok() const;
  const Status& status() const;
  T& value();                      // ASTRA_ASSERT(ok())
  T&& take();
 private:
  std::variant<Status, T> v_;
};
```

- Load/validate/create paths return `Status`/`Result`. Internal invariants use asserts.
- `create()`/`load` wrap `try/catch(std::bad_alloc, std::exception)` and convert to `Status`.
- No exception ever crosses the Python/C++ boundary; pybind maps `Status` to a Python exception.
- `run()` must not allocate on the success path.

### 5.2 Span (`core/span.h`)
Project-defined minimal `Span<T> { T* p; size_t n; }` (C++17 has no `std::span`): ctors from `std::vector`, `std::array`, C array, `(ptr,size)`; `size()`, `[]`, `begin/end`, `subspan`. Bounds checked with `ASTRA_ASSERT` at API boundaries.

### 5.3 Types (`core/dtype.h`, `core/shape.h`, `core/tensor.h`)

```cpp
enum class DType { F32 };                         // v1: fp32 only
enum class Kind  { Input, Output, Weight, Activation };

using Shape   = SmallVec<int64_t,4>;              // rank 1..4
using Strides = SmallVec<int64_t,4>;              // in ELEMENTS

struct MemoryHandle { int32_t space; size_t offset; };
// space: 0 = activation arena, 1 = weights, 2 = external (caller-bound I/O)

struct TensorInfo {                               // IR-level metadata
  int id; std::string name; Shape shape; DType dt; Kind kind;
  size_t w_off;                                   // byte offset in weights.bin (Weight only)
};

template <class P> struct TensorT {               // runtime non-owning view
  int id; P data; Shape shape; Strides strides; DType dt;
  template <class T> auto* as() const;
};
using TensorView    = TensorT<const void*>;
using MutTensorView = TensorT<void*>;
```

Shape rules (v1):
- rank 1..4; every dim >= 1; **zero-size tensors rejected** (`BadFormat`).
- `numel`/`bytes` use **checked multiplication**; overflow returns `Status`.
- Strides in elements. Helper `is_contiguous()`. Views (transpose/reshape) may be non-contiguous; each op declares supported stride patterns and returns `UnsupportedOp` otherwise. **No silent copies.**

### 5.4 Graph IR (`graph/graph.h`)

```cpp
enum class Op { Gemm, MatMul, Add, Relu, Gelu, Softmax, LayerNorm,
                Reshape, Transpose, Contiguous };   // see section 0.5 R2
using Attr = std::variant<int64_t, double, bool, std::vector<int64_t>>;

enum class Act { None, Relu, Gelu };
struct Epilogue { int bias_id = -1; Act act = Act::None; };   // set by optimizer

struct Node {
  int id; Op op;
  std::vector<int> in, out;                       // tensor ids
  std::map<std::string, Attr> attrs;              // explicit, typed, NO defaults
  Epilogue epi;
};

struct Graph {
  std::vector<TensorInfo> tensors;
  std::vector<Node> nodes;                        // topologically ordered
  std::vector<int> inputs, outputs;
  uint32_t version;
  Status validate() const;                        // SSA, topo order, dtypes, required attrs, ids in range
};

Result<Graph> load_graph(const std::string& json_path);
Status infer_shapes(Graph&);                      // compare against exported shapes; mismatch -> ShapeMismatch
```

Required attributes (exporter MUST write all; loader rejects missing):

| Op | Inputs -> Outputs | Attributes |
|---|---|---|
| Gemm | A[M,K], B, (bias optional later) -> C[M,N] | `transB` (bool), `alpha` (double), `beta` (double) |
| Add | X, Y -> Z | none (Y.shape must equal a trailing suffix of X.shape; see R2) |
| Relu | X -> Y | none |
| Gelu | X -> Y | `approx` (int64: 0 = erf, 1 = tanh) |
| Softmax | X -> Y | `axis` (int64; v1 supports last axis only) |
| LayerNorm | X, gamma, beta -> Y | `axis` (int64; last axis only), `eps` (double) |
| MatMul / Reshape / Transpose / Contiguous | see section 0.5 R2 | see section 0.5 R2 |

`nn.Linear(in,out)` is exported as `Gemm(x, W[out,in], transB=1)` followed by `Add` of bias (the optimizer may fuse bias+activation into the Gemm epilogue).

### 5.5 Allocators (`memory/allocator.h`)

```cpp
struct AllocStats { size_t live, peak, n_alloc, n_free, frag_bytes; };

struct IAllocator {
  virtual void*      alloc(size_t bytes, size_t align = 64) = 0;
  virtual void       free(void*) = 0;
  virtual AllocStats stats() const = 0;
  virtual ~IAllocator() = default;
};
// Implementations:
//   SystemAllocator  : aligned_alloc / posix_memalign, tracks stats
//   ArenaAllocator   : bump over one block, free() is a no-op, reset() reclaims all
//   FreeListPool     : (M4, benchmark baseline) size classes, split + coalesce
```

Fragmentation definitions (report exactly these):
- FreeListPool: `external_frag = 1 - largest_free_block / total_free_bytes`.
- Planned arena: **not called fragmentation.** Report `utilization = sum(live bytes at peak) / arena_bytes` and `alignment_padding` separately.

### 5.6 Memory planner (`memory/planner.h`)

```cpp
struct PlanOpts   { size_t align = 64; bool inplace = true; };
struct ScratchReq { std::vector<size_t> per_node; };   // DATA, not a callback

struct Plan {
  std::vector<MemoryHandle> handle;      // per tensor id
  size_t arena_bytes;                    // whole block = [activations | scratch]
  size_t activation_bytes;               // aligned activation peak region
  size_t scratch_offset, scratch_bytes;  // scratch_bytes = max(per_node) (sequential executor)
  size_t lb_raw, lb_aligned;             // lower bounds
  std::vector<int> order;                // execution order
};

Result<Plan> plan_memory(const Graph&, const PlanOpts&, const ScratchReq&);
```

The runtime layer (which sees both planner and backend) builds `ScratchReq` from `backend.scratch_bytes(node)`. The planner never includes backend headers.

### 5.7 Backend (`backend/backend.h`)

```cpp
struct ExecCtx {
  int    threads = 1;
  void*  scratch = nullptr;
  size_t scratch_bytes = 0;
  // future: stream/queue handle (v4) -- default behavior is synchronous
};

struct IBackend {
  virtual Status execute(const Node&, Span<const TensorView> in,
                         Span<MutTensorView> out, ExecCtx&) = 0;
  virtual size_t scratch_bytes(const Node&) const = 0;
  virtual const char* name() const = 0;
  virtual ~IBackend() = default;
};
```

Backend never owns allocation policy. `CpuBackend` holds an op table, dispatches Gemm by `(M,N,K)` using a crossover table (determined by benchmark), and looks up prepacked weights by tensor id.

### 5.8 Executor (`runtime/executor.h`)

```cpp
struct ExecOpts { int threads = 1; bool stage_io = false; bool profile = false; };

class Executor {
 public:
  static Result<Executor> create(Graph&&, WeightStore&&, Plan&&,
                                 std::unique_ptr<IBackend>, ExecOpts);
  Status run(Span<const TensorView> ext_in, Span<MutTensorView> ext_out);
  // move-only, non-copyable, NOT thread-safe (one instance per thread)
 private:
  Graph g_; WeightStore w_; Plan p_; /* arena block, staging buffers */
};
```

### 5.9 Profiler (`profiler/profiler.h`)

```cpp
struct Scope { Scope(const char* name, int node_id); ~Scope(); };  // RAII; no-op when disabled
struct Counters { uint64_t bytes_in, bytes_out, ns; };
void dump_chrome_trace(const std::string& path);
```

Chrome-trace events (`"ph":"X"`): `name, ts, dur, pid, tid, args{node_id, bytes_in, bytes_out}`.

---

## 6. Ownership contracts and invariants

### 6.1 Ownership

| # | Contract |
|---|---|
| O1 | `WeightStore` owns the mmap'd file and the prepacked buffers (explicit alignment/offsets); read-only after load; lifetime = Executor |
| O2 | The arena block is allocated **once** in `create()`, 64B-aligned, freed in the destructor; layout `[activations \| scratch]`, each region start 64B-aligned |
| O3 | Tensor views are non-owning, valid only during `run()`; no raw pointer is stored across runs; `Graph`/`Plan` hold ids + `MemoryHandle` only, never pointers |
| O4 | External I/O is caller-owned. Contiguous (any alignment) -> **zero-copy bind**; kernels use unaligned loads/stores (`loadu/storeu`) on external operands. Non-contiguous -> `UnsupportedOp` unless `ExecOpts.stage_io=true` (explicit opt-in; staging buffers allocated once in `create()`; counter `io_copy_bytes` exposed). **No silent copying.** |
| O5 | `Graph` and `Plan` are immutable after `create()` |
| O6 | `Executor` is move-only, non-copyable, not thread-safe |
| O7 | `run()` performs zero application-level heap allocations (OpenMP runtime internals documented separately; error paths excluded) |
| O8 | OpenMP is used only inside `Gemm`; no nested parallelism |
| O9 | Partial-failure safety: RAII wrappers (`MmapFile`, `ArenaBlock`, `PackedBuf`); `create()` builds locals and moves into `Executor` last |

The Python binding copies I/O by default (`np.ascontiguousarray` explicitly in Python; never inside C++ `run()`).

### 6.2 Invariants (each must have a test)

| # | Invariant |
|---|---|
| I1 | Every activation handle lies in `[0, activation_bytes)`, is 64B-aligned; scratch region included in bounds checks |
| I2 | No two simultaneously-live tensors overlap. Live interval = `[def_idx, last_use_idx]` **inclusive**. Overlap permitted only if intervals are disjoint (`last_use(A) < def(B)`) or it is an in-place pair (same node, op declared in-place-safe/elementwise, input has a single consumer, same size). **The checker is an independent code path** that re-derives lifetimes from the graph (not from planner internals) |
| I3 | Every graph output is written exactly once per run. SSA guarantees single producer statically; runtime test poisons outputs with a NaN canary before run to detect missing writes |
| I4 | `activation_peak >= lb_aligned`. Memory categories (activations, scratch, padding) are reported separately and compared only like-for-like. vs-malloc comparison includes activation + scratch on both sides |
| I5 | Fused (epilogue) and unfused results agree within tolerance |
| I6 | Loader rejects: unknown version/endian/dtype, bad CRC, missing attrs, out-of-range ids, non-topological order, shape mismatch |

---

## 7. Export format

### 7.1 `graph.json`

```json
{
  "version": 1,
  "tensors": [
    {"id":0,"name":"x","shape":[8,64],"dtype":"f32","kind":"input"},
    {"id":1,"name":"fc1.weight","shape":[128,64],"dtype":"f32","kind":"weight","w_off":0},
    {"id":2,"name":"fc1.bias","shape":[128],"dtype":"f32","kind":"weight","w_off":32768},
    {"id":3,"name":"t3","shape":[8,128],"dtype":"f32","kind":"activation"}
  ],
  "nodes": [
    {"id":0,"op":"Gemm","in":[0,1],"out":[3],
     "attrs":{"transB":true,"alpha":1.0,"beta":0.0}}
  ],
  "inputs":[0], "outputs":[3]
}
```

Nodes are stored in topological order; the C++ loader **re-validates** the order.

### 7.2 `weights.bin`
Header: magic (`ASTW`), version (u32), endian marker, dtype, tensor count, then per-weight table `{id, offset, nbytes, crc32}`. Tensor data raw fp32, each 64B-aligned. CRC32 is an integrity check against accidental corruption only.

### 7.3 Exporter rules (`python/astrart_export/`)
- `torch.fx.symbolic_trace(model)` + `ShapeProp` on a fixed example input.
- **Op whitelist:** `nn.Linear`, `F.relu`, `F.gelu`, `F.softmax`, `nn.LayerNorm`, `torch.matmul`/`@` (2-D, and batched in transformer block), `+` (trailing-dim broadcast), `transpose/reshape` as views where supported. Anything else -> **hard error naming the op.** No silent fallback.
- Test models are *your own* `nn.Module`s (`models/mlp.py`, `models/transformer_block.py`). HuggingFace models are out of scope (they break symbolic tracing).
- Export `GELU` with explicit `approx` (erf vs tanh must match what PyTorch used).

---

## 8. Memory planner algorithm

1. Take execution order = stored topological order. Assign index `i` to each node.
2. For each activation tensor compute `def_idx` (producer node) and `last_use_idx` (last consumer; graph outputs live to the end).
3. Size each tensor with **checked arithmetic**, round up to 64B.
4. **Views** (transpose/reshape) alias the base tensor's handle with different strides; they get no allocation; base lifetime extends to the view's last use.
5. **In-place:** allowed only if the op is declared in-place-safe, the input has exactly one consumer, sizes equal, and the input is not a graph input/weight.
6. **Offset assignment (greedy by size):** sort by size descending (tie-break by `def_idx`); for each tensor, scan existing placed tensors whose lifetime intersects, find the lowest aligned offset gap that fits (best-fit among gaps), place it. Track `activation_bytes = max(offset+size)`.
7. Compute `lb_raw = max_t sum(size_i live at t)` and `lb_aligned` with each size rounded to 64B.
8. Compute `scratch_bytes = max(per_node scratch)` (sequential executor) and place scratch after activations at a 64B-aligned offset; `arena_bytes = scratch_offset + scratch_bytes`.
9. Verify with the independent checker (I2) in tests and in debug builds.

Also implement two comparison strategies for benchmarks: "no reuse" (sum of sizes) and "real malloc run" (measure actual peak of a SystemAllocator-backed execution).

---

## 9. GEMM specification

Row-major fp32. `C = alpha * A * op(B)` (output-only; `beta` must be 0, see R1), then optional epilogue (`+ bias`, `Relu|Gelu`). Support `transB`. Batched variant is the `MatMul` op (R2).

### 9.1 Ladder (each version kept, benchmarked, selectable by name)

| Ver | Implementation |
|---|---|
| V1 | naive `ijk` (reference/correctness only) |
| V2 | `ikj` loop order (fair naive baseline) |
| V3 | cache blocking (`MC,KC,NC`) |
| V4 | packed A/B panels (BLIS-style loops: `jc -> pc -> ic -> jr -> ir`) |
| V5 | SIMD microkernel (AVX2/FMA first; AVX-512 optional behind a runtime check) with **bias/activation epilogue applied in registers before store** |
| V6 | OpenMP over outer (`jc`/`ic`) blocks, configurable thread count |

### 9.2 Tile selection
- Read cache sizes and SIMD flags from `hw.json` (produced by `tools/hwchar`).
- Choose initial register tile from SIMD width and register count (e.g. 6x16 on AVX2 as a *starting guess*, then **sweep** `MR,NR,MC,KC,NC`). Record the sweep results; final values live in a table keyed by CPU capability, not as magic constants.
- Rule of thumb for starting points only: `KC` so a micro-panel fits L1; `MC*KC*4B <= ~L2/2`; `NC*KC*4B <= ~L3/2`.

### 9.3 Required behaviors
- Prepack constant weights once at load (`WeightStore`), amortizing pack cost. Benchmark pack cost separately.
- Small-size crossover: for small `(M,N,K)` packing overhead can lose to V2. Determine crossover points by benchmark and store in the dispatch table.
- Handle edge tiles (M, N not multiples of tile sizes) correctly; test odd sizes (1, 7, 63, 65, 127).
- Unaligned loads/stores for external operands; aligned allowed for arena/packed buffers.
- Verify every version against V1 and against torch/numpy within tolerance (D17).

### 9.4 Reference numbers to measure (never assume)
- `Peak_GFLOPS ≈ cores * freq_GHz * FMA_units * SIMD_lanes * 2` as a *theoretical* number, **plus** a measured FMA microbenchmark peak.
- Memory bandwidth from a STREAM-style copy/triad.
- Report GFLOPS and % of *measured* peak, and a roofline plot (arithmetic intensity `I = FLOPs/Bytes` vs attainable performance `min(peak, I * BW)`).

---

## 10. Operators (v1)

| Op | Notes |
|---|---|
| Gemm | as section 9 |
| Add | trailing-dim broadcast only; contiguous fast path |
| Relu | elementwise; in-place-safe |
| Gelu | both `erf` and `tanh` variants via `approx` attr; in-place-safe |
| Softmax | last axis; **numerically stable** (subtract row max); contiguous rows |
| LayerNorm | last axis; `eps` explicit; compute mean/var in a numerically careful manner (two-pass or Welford) |

First model: **MLP** (Gemm/Add/Relu). Second: **one transformer block** (LayerNorm, Q/K/V Gemms, batched matmul for attention scores, Softmax, Gemm, residual Add, Gelu FFN). For the transformer block, attention uses fixed shapes (no mask beyond what the module defines; causal mask can be an additive constant tensor). Conv2d is excluded.

---

## 11. Validation and testing

### 11.1 Numerical tolerance
`abs(x - y) <= atol + rtol * abs(y)`; start `atol=1e-5, rtol=1e-4` for fp32 single ops, document any looser tolerance with a reason (e.g. long reductions). Never demand bitwise equality.

### 11.2 Test layers
1. **C++ unit tests (GoogleTest):** Status/Result (incl. move-only T), Span bounds, shape/stride/overflow, allocators + stats, planner (I1-I5), checker, loader rejection cases (I6), each op vs a scalar reference.
2. **Golden tests (pytest):** per-op single-node graphs exported from torch, run through AstraRT, compared to torch. Fixed seeds, fixed thread counts.
3. **Per-layer activation dump:** debug mode dumps every intermediate tensor so divergence vs torch can be localized to a node.
4. **End-to-end:** MLP, then transformer block, `allclose` vs torch.
5. **Allocation test (O7):** global `operator new` override with a `thread_local` armed flag counting allocations only inside `run()` (run with `threads=1`); the test also asserts the hook fires on a known-allocating control (guards against false negatives).
6. **Poison tests:** NaN-canary on outputs (I3); out-of-bounds handle injection must be caught at load (I1/I6).
7. **Edge-case matrix:** zero-size and invalid dims (rejected), integer overflow in size computation, non-contiguous strides (accepted only where declared, else `UnsupportedOp`), alignment violations, odd GEMM sizes, empty/corrupt/truncated files, wrong CRC, wrong version.
8. **Sanitizers:** ASan+UBSan on all tests in CI; TSan job separate.

---

## 12. Benchmark methodology and experiments

Write `docs/METHODOLOGY.md` **before** reporting any comparison number.

### 12.1 Methodology
- Warmup iterations (discarded); N timed iterations; report **median and p95**; also CV%.
- Pin to a core (optional, platform-dependent); record CPU frequency governor/turbo state (informational, not guaranteed).
- Noise policy: if CV% exceeds a threshold (e.g. 5%), rerun and note it.
- Every report states: CPU model, core/thread count, cache sizes, SIMD flags, OS, compiler + flags, git commit, thread count, matrix sizes, iterations.
- CSV output for every benchmark; plots generated from CSVs by script (`bench/plot.py`).
- Harness uses a `do_not_optimize`-style barrier so the compiler cannot elide work.

### 12.2 Experiments (report all, including null results)

| # | Baseline -> Variant | Metrics |
|---|---|---|
| E1 | GEMM V1 -> V2 -> V3 -> V4 -> V5 -> V6, vs Eigen/OpenBLAS ceiling | GFLOPS, % of measured peak, roofline |
| E2 | `SystemAllocator` vs `FreeListPool` vs planned arena (activation workloads) | allocation count, peak bytes, alloc latency, frag/utilization |
| E3 | Planned arena peak vs `lb_aligned` vs `lb_raw` vs real-malloc peak | utilization %, gap to lower bound |
| E4 | Unfused vs GEMM-epilogue-fused (bias+act) | latency, bytes moved |
| E5 | Prepacked weights vs pack-per-call; small-size crossover | latency per size, crossover point |
| E6 | Thread scaling 1..N (OpenMP intra-op) | speedup, parallel efficiency |
| E7 | End-to-end MLP and transformer block vs PyTorch CPU (and vs ONNX Runtime if installed) | latency p50/p95, peak RSS |

Final comparison table in `docs/BENCHMARKS.md`; unmeasured cells say `NOT MEASURED`.

---

## 13. Implementation plan (v1): five weeks, milestones with exit criteria

### M1 / Week 1: foundation, hardware characterization, naive ops

| Task | Details |
|---|---|
| W1.1 | Repo, CMake presets (debug/asan-ubsan/release/tsan), CI skeleton, FetchContent for GoogleTest |
| W1.2 | `status.h`, `span.h`, `assert.h`, `dtype.h`, `shape.h` (checked math), `tensor.h` + tests |
| W1.3 | `tools/hwchar`: CPU model, cores/threads, L1d/L2/L3 + cacheline, SIMD flags (avx2/avx512/fma/vnni/bf16), governor; FMA peak (1 thread and all threads); STREAM copy/triad; writes `hw.json`. Commit the dev machine's `hw.json` |
| W1.4 | `docs/METHODOLOGY.md` (before any comparison numbers) |
| W1.5 | `SystemAllocator`, `ArenaAllocator` + stats + tests |
| W1.6 | Naive CPU ops (Gemm V1/V2, Add, Relu) + scalar-reference C++ tests (no PyTorch dependency in M1; see R6) |
| W1.7 | Bench harness (`bench/harness.h`, CSV out), GEMM V1/V2 bench for sizes 64..2048, GFLOPS table |

**Exit:** CI green; all tests clean under ASan/UBSan; `hw.json` committed; V1/V2 GFLOPS recorded.

### M2 / Week 2: GEMM optimization ladder
- V3 blocked, V4 packed, V5 SIMD microkernel (+ epilogue), crossover bench, Eigen/OpenBLAS ceiling (optional dep), tile sweep script.
- Roofline plot script.

**Exit:** E1 report with measured GFLOPS and % of measured peak; all GEMM versions agree with V1 within tolerance on odd sizes; sweep results recorded.

### M3 / Week 3: export, load, execute an MLP end to end
- `python/astrart_export/` exporter, whitelist, `ShapeProp`; `graph.json` + `weights.bin` writer with CRC.
- C++ `load_graph`, `load_weights` (mmap), `Graph::validate`, `infer_shapes` (dual check).
- `Executor` v0 using a trivial placement (one buffer per tensor from `SystemAllocator`); `CpuBackend` op table.
- pybind11 binding (`Runtime.load`, `run`), explicit `np.ascontiguousarray` in Python.
- Loader rejection tests (I6).
- Per-op pytest golden tests vs torch (moved here from M1; see R6).

**Exit:** an `nn.Module` MLP runs through AstraRT and matches torch (`allclose`); loader rejects all corrupt-input cases.

### M4 / Week 4: memory planner, prepack, fusion, OpenMP
- `plan_memory` (sections 5.6 and 8) + independent checker (I1-I5); views, in-place, scratch region.
- Executor switches to the single arena block; allocation-count test (O7).
- `FreeListPool` (benchmark baseline) with split/coalesce and the fragmentation metric.
- Prepacked weights in `WeightStore`; optimizer pass marking GEMM epilogue fusion (bias + Relu/Gelu); constant folding and DCE passes (cheap).
- OpenMP in Gemm V6; thread-scaling bench.
- TSan CI job.

**Exit:** E2, E3, E4, E5, E6 reports; I1-I5 tests pass; zero heap allocs in `run()`; MLP still matches torch.

### M5 / Week 5: transformer block, profiler, report
- LayerNorm, Softmax, Gelu, batched matmul; custom `transformer_block.py`; per-layer activation dump.
- Profiler with Chrome-trace export; per-op time and bytes.
- E7 end-to-end vs PyTorch CPU.
- Docs: `ARCHITECTURE.md`, `MEMORY_DESIGN.md`, `BENCHMARKS.md`, `DESIGN_DECISIONS.md`, README with diagrams and reproduction commands.

**Exit (v1 DONE):** see section 15.

### Cut order if time slips
transformer block -> OpenMP scaling study -> in-place reuse. **Never cut:** GEMM ladder, planner + checker, validation, methodology and benchmarks.

---

## 14. Roadmap v2-v5 (do NOT start until the user confirms the v1 gate)

**Gate rule:** version N starts only after version N-1 has a working implementation, correctness validation, a reproducible benchmark report, and a named bottleneck motivating N. Each version repeats the loop: requirements -> limits of N-1 -> HLD -> LLD -> review -> freeze -> build -> benchmark -> document.

| Ver | Goal | Key contents | Exit criteria |
|---|---|---|---|
| **v2A** (Core) | GPT-style decode runtime | nanoGPT-class custom `nn.Module` (FX-traceable); separate prefill and decode graphs; **sequence-length buckets** (plan per bucket, cached; pad to bucket) instead of true dynamic shapes; KV-cache preallocated at max length (single-sequence baseline only); fused tiled attention with online softmax; Add+LayerNorm fusion; sampling (greedy, top-k, temperature); tokenizer via existing library (outside runtime benchmarks) | Logits match torch within tolerance over N tokens; prefill and decode tokens/s reported separately; roofline shows decode memory-bound; **pad-mask test:** padded positions must not affect logits (bucketed vs exact-length run match within tolerance) |
| **v2B** (Core) | Paged KV-cache | Fixed-size block allocator (free-list justified here: dynamic lifetimes); block tables; sequence lifecycle (create/append/free); reclamation; fragmentation benchmark | Paged beats the v2A prealloc baseline on mixed-length workloads; KV invariants hold (a block belongs to at most one active sequence unless explicitly refcount-shared; no reclamation while an op uses it) |
| **v3** (Advanced) | Low precision | bf16/fp16 storage with fp32 accumulation (runtime CPUID detect + fp32 fallback); int8 weight-only, per-channel scales, dequant in microkernel prologue; optional W8A8 with VNNI; perplexity/logit-error harness | Measured decode speedup vs roofline-predicted bytes ratio (explain divergence); accuracy cost per precision mode reported |
| **v4** (Advanced) | Concurrent serving | Command queues + events (use the reserved `ExecCtx` hook); thread budget `P_inter * T_intra <= cores`; continuous batching; shared paged KV with block tables and refcounts; admission control; WAR-aware planner (parallel graph execution needs write-after-read edges); inter-op parallelism study (null result acceptable) | Throughput-vs-batch curve; latency p50/p95; TSan + ASan clean; concurrent outputs equal sequential reference; stress tests with no corruption |
| **v5** (Research, stretch) | Heterogeneous execution research | Emulated second device (separate memory space, real copies through a bandwidth-limited path, own queue/thread pool); analytic cost model **calibrated on measured GEMM/memcpy and validated on held-out workloads (report MAPE)**; cost-based vs fixed placement; optional modeled interconnect | Placement gains verified against *measured* emulated timing, never against the model alone; all results labeled "emulated" or "modeled", never "hardware speedup" |
| **Release** | Packaging | Python package, `make bench` reproduction scripts, perf-regression CI, API stability notes, baselines vs PyTorch CPU / Eigen / ONNX Runtime / llama.cpp (identical workloads, disclosed hardware), technical write-up of roofline findings | Anyone can reproduce the headline tables |

Explicitly **cut** from the plan: real GPU backend (unscoped, separate project), distributed/tensor/pipeline parallelism (too large to do credibly solo), speculative decoding (deferred), true dynamic shapes (deferred; buckets used instead), Conv2d.

Optional measurements (only if hardware supports them): RAPL energy for tokens/s/W (report "unavailable" otherwise).

---

## 15. Definition of done: v1

- [ ] CI green (ASan+UBSan, release); TSan job present.
- [ ] MLP and transformer block run through AstraRT and match torch within documented tolerance.
- [ ] I1-I6 tests pass; independent overlap checker in place.
- [ ] `run()` performs zero application-level heap allocations (verified by test).
- [ ] GEMM V1-V6 implemented, verified, benchmarked, with roofline plot and Eigen/OpenBLAS ceiling (if available).
- [ ] E1-E7 reports in `docs/BENCHMARKS.md`, with hardware specs and methodology; unmeasured items marked `NOT MEASURED`.
- [ ] `docs/` complete: ARCHITECTURE, MEMORY_DESIGN, METHODOLOGY, BENCHMARKS, DESIGN_DECISIONS (include the debate history: what was proposed, what was challenged, what changed).
- [ ] README with architecture diagram, build/test/bench reproduction commands, honest limitations.

---

## 16. Pitfalls checklist (known risks, check as you go)

- Tiling alone gives modest speedup; packing + microkernel gives the large jump. Don't stop at V3.
- Comparing against `ijk` inflates speedups; use `ikj` and Eigen/OpenBLAS.
- FP reordering (tiling/SIMD/fusion) changes results slightly; use tolerances, stable softmax (subtract max), explicit LayerNorm `eps`.
- GELU `erf` vs `tanh` mismatch is a classic silent bug; the attribute is explicit.
- `torch.fx.symbolic_trace` fails on data-dependent control flow and many HF models; use your own modules.
- Arena "memory savings" computed against the sum of all tensor sizes are exaggerated; compare against a real malloc run and the lower bound.
- Alignment: arena/weights 64B; external I/O (e.g. NumPy) may be only 16B aligned, so use unaligned load/store there.
- OpenMP + TSan gives false positives with libgomp; use LLVM libomp (Archer) or `OMP_NUM_THREADS=1` for planner/executor logic.
- Frequency scaling/turbo makes benchmarks noisy; record governor, use medians, report CV%.
- Do not claim "inference runtime parity" with PyTorch/ONNX Runtime. Claim: "memory-aware static-graph runtime, validated against PyTorch, benchmarked with roofline analysis."

---

## 17. Resume line (fill numbers only from real measurements)

> **AstraRT**: static-graph C++17 inference runtime. FX-exported IR, lifetime-based arena memory planner, packed/SIMD GEMM with fused epilogue and prepacked weights; validated against PyTorch (`allclose`) and benchmarked against Eigen with roofline analysis.

---

## 18. First instructions to execute

1. Create the repo layout (section 3) and `AGENTS.md` containing: "Read `ASTRART_SPEC.md` first. Follow its rules."
2. Implement **M1 / Week 1** exactly as listed, in order.
3. After each task: build, test (ASan+UBSan), commit with a clear message.
4. When M1's exit criteria are met, report results to the user (include `hw.json` contents and the V1/V2 GFLOPS table) and proceed to M2 unless told otherwise.