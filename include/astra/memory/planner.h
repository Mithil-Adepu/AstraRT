#pragma once
#include "astra/graph/graph.h"
namespace astra {
struct PlanOpts {
  size_t align = 64;
  bool inplace = true;
};
struct ScratchReq {
  std::vector<size_t> per_node;
}; // DATA, not a callback

struct Plan {
  std::vector<MemoryHandle> handle; // per tensor id
  size_t arena_bytes;               // whole block = [activations | scratch]
  size_t activation_bytes;          // aligned activation peak region
  size_t scratch_offset,
      scratch_bytes; // scratch_bytes = max(per_node) (sequential executor)
  size_t lb_raw, lb_aligned; // lower bounds
  std::vector<int> order;    // execution order
};

Status check_plan(const Graph &, const Plan &, const ScratchReq &);
Result<Plan> plan_memory(const Graph &, const PlanOpts &, const ScratchReq &);
} // namespace astra
