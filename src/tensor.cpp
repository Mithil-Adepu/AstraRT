#include "astrart/tensor.hpp"
#include <stdexcept>
#include <utility>
namespace astrart {
std::size_t elements(const Shape &shape) {
  if (shape.empty())
    throw std::invalid_argument("empty shape");
  std::size_t count = 1;
  for (auto dim : shape) {
    if (!dim)
      throw std::invalid_argument("zero dimension");
    if (count > std::vector<float>().max_size() / dim)
      throw std::length_error("tensor too large");
    count *= dim;
  }
  return count;
}
Tensor::Tensor(Shape shape)
    : shape_(std::move(shape)), storage_(elements(shape_)) {}
void Tensor::reshape(Shape shape) {
  if (elements(shape) != size())
    throw std::invalid_argument("reshape changes element count");
  shape_ = std::move(shape);
}
const float &Tensor::at(const Shape &index) const {
  if (index.size() != shape_.size())
    throw std::invalid_argument("index rank mismatch");
  std::size_t offset = 0;
  for (std::size_t i = 0; i < index.size(); ++i) {
    if (index[i] >= shape_[i])
      throw std::out_of_range("index outside tensor");
    offset = offset * shape_[i] + index[i];
  }
  return storage_.at(offset);
}
float &Tensor::at(const Shape &index) {
  return const_cast<float &>(std::as_const(*this).at(index));
}
} // namespace astrart
