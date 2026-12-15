#include "astrart/workspace.hpp"
#include <stdexcept>
namespace astrart {
Tensor &Workspace::acquire(std::size_t stage, std::size_t rows,
                           std::size_t cols) {
  auto &t = slots_[stage % 2];
  if (!rows || !cols || rows > t.storage_.max_size() / cols)
    throw std::invalid_argument("invalid workspace dimensions");
  const auto count = rows * cols;
  const bool grows = count > t.storage_.capacity();
  t.storage_.resize(count);
  growths_ += grows;
  t.shape_.resize(2);
  t.shape_[0] = rows;
  t.shape_[1] = cols;
  return t;
}
std::size_t Workspace::reserved_bytes() const noexcept {
  return (slots_[0].storage_.capacity() + slots_[1].storage_.capacity()) *
         sizeof(float);
}
} // namespace astrart
