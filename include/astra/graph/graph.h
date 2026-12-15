#pragma once
#include "astra/core/node.h"
namespace astra {
struct Graph {
  std::vector<TensorInfo> tensors;
  std::vector<Node> nodes; // topologically ordered
  std::vector<int> inputs, outputs;
  uint32_t version;
  Status
  validate() const; // SSA, topo order, dtypes, required attrs, ids in range
};

Result<Graph> load_graph(const std::string &json_path);
Status infer_shapes(
    Graph &); // compare against exported shapes; mismatch -> ShapeMismatch

inline bool view(Op op) { return op == Op::Transpose || op == Op::Reshape; }
} // namespace astra
