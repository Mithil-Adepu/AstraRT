#pragma once
#include "astra/backend/cpu_backend.h"
#include "astra/graph/optimizer.h"
#include "astra/runtime/queue.h"
#include "link.h"
#include <string_view>
namespace astra::emulation {
struct Metrics {
  double elapsed_ns = 0, transfer_ns = 0;
  size_t payload = 0, copies = 0;
  std::vector<double> node_ns;
};
// Single caller, persistent weights. H runs inline and D on a separate queue.
class Chain {
  Graph graph_;
  WeightStore weights_;
  Link link_;
  CpuBackend cpu_;
  std::vector<TensorView> host_, device_;
  std::vector<Block> buffers_, packed_;
  std::vector<size_t> sizes_;
  Metrics metrics_;
  size_t upload_ = 0;
  CommandQueue queue_;
  Status execute(int, ExecCtx &);
  void transfer(int, bool);

public:
  Chain(const std::string &directory, double gb_s, int device_threads);
  Status run(Span<const float> input, Span<float> output,
             std::string_view placement);
  const Graph &graph() const { return graph_; }
  const Metrics &metrics() const { return metrics_; }
  size_t upload_bytes() const { return upload_; }
};
} // namespace astra::emulation
