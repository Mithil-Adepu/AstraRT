#include "astra/profiler/profiler.h"
#pragma once
#include "astra/memory/planner.h"
#include "astra/memory/waves.h"
#include "astra/memory/weight_store.h"
#include "astra/runtime/queue.h"
namespace astra {
struct ExecOpts {
  int threads = 1;
  bool stage_io = false;
  bool profile = false;
  bool prepack = false;
  bool capture = false;
  size_t inter_op = 1;
};

class Executor {
public:
  std::vector<Event> events;
  std::vector<std::vector<float>> snapshots;
  size_t io_copy_bytes = 0;
  double pack_us = 0;
  static Result<Executor> create(Graph &&, WeightStore &&, Plan &&,
                                 std::unique_ptr<IBackend>, ExecOpts);
  Status run(Span<const TensorView> ext_in, Span<MutTensorView> ext_out);
  // move-only, non-copyable, NOT thread-safe (one instance per thread)
  const Graph &graph() const { return g_; }
  const Plan &plan() const { return p_; }

private:
  std::unique_ptr<IBackend> cpu_;
  ExecOpts opts_;
  Waves waves_;
  std::vector<std::unique_ptr<CommandQueue>> queues_;
  std::vector<CommandQueue::CompletionEvent> completions_;
  Status execute_node(int, ExecCtx &);
  Status dispatch();
  std::vector<TensorView> slots_;
  std::vector<Block> stage_;
  Block arena_{nullptr, std::free};
  Graph g_;
  WeightStore w_;
  Plan p_; /* arena block, staging buffers */
};
} // namespace astra
