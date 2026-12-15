#pragma once
#include "astrart/ops.hpp"
#include "astrart/workspace.hpp"
namespace astrart {
struct Dense {
  Tensor weights, bias;
  bool activate = false;
};
// Use one session per concurrent caller. Output belongs to the caller.
class Session {
public:
  explicit Session(std::vector<Dense> layers);
  void run(const Tensor &input, Tensor &output, Kernel kernel = Kernel::Tiled);
  const Workspace &workspace() const noexcept { return pool_; }

private:
  std::vector<Dense> layers_;
  Workspace pool_;
};
} // namespace astrart
