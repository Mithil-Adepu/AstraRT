#pragma once
#include "astrart/tensor.hpp"
#include <array>
namespace astrart {
// Two slots suffice for a linear chain. Each borrow lasts until the
// next write to that slot. Contents must be overwritten before reading.
class Workspace {
public:
  Tensor &acquire(std::size_t stage, std::size_t rows, std::size_t cols);
  std::size_t reserved_bytes() const noexcept;
  std::size_t growths() const noexcept { return growths_; }

private:
  std::array<Tensor, 2> slots_{Tensor({1, 1}), Tensor({1, 1})};
  std::size_t growths_ = 0;
};
} // namespace astrart
