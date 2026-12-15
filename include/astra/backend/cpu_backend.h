#pragma once
#include "backend.h"
namespace astra {
struct CpuBackend final : IBackend {
  Status execute(const Node &, Span<const TensorView>, Span<MutTensorView>,
                 ExecCtx &) override;
  size_t scratch_bytes(const Node &) const override { return 0; }
  const char *name() const override { return "cpu"; }
};
} // namespace astra
