#pragma once
#include "astra/core/node.h"
namespace astra {
class CommandQueue;
struct ExecCtx {
  int threads = 1;
  void *scratch = nullptr;
  size_t scratch_bytes = 0;
  const float *packed = nullptr;
  uint64_t pack_ns = 0;
  CommandQueue *queue = nullptr;
};

struct IBackend {
  virtual Status execute(const Node &, Span<const TensorView> in,
                         Span<MutTensorView> out, ExecCtx &) = 0;
  virtual size_t scratch_bytes(const Node &) const = 0;
  virtual const char *name() const = 0;
  virtual ~IBackend() = default;
};
} // namespace astra
