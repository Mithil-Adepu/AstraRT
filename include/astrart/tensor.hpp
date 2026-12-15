#pragma once
#include <cstddef>
#include <vector>
namespace astrart {
using Shape = std::vector<std::size_t>;
std::size_t elements(const Shape &shape);

// Owning, contiguous, row-major float32 storage.
class Tensor {
  friend class Workspace;

public:
  explicit Tensor(Shape shape);
  const Shape &shape() const noexcept { return shape_; }
  std::size_t size() const noexcept { return storage_.size(); }
  float *data() noexcept { return storage_.data(); }
  const float *data() const noexcept { return storage_.data(); }
  void reshape(Shape shape);
  float &at(const Shape &index);
  const float &at(const Shape &index) const;

private:
  Shape shape_;
  std::vector<float> storage_;
};
} // namespace astrart
