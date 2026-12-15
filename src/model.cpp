#include "astrart/model.hpp"
#include <stdexcept>
#include <utility>
namespace astrart {
Session::Session(std::vector<Dense> layers) : layers_(std::move(layers)) {
  if (layers_.empty())
    throw std::invalid_argument("empty network");
  std::size_t prev = 0;
  for (const auto &layer : layers_) {
    auto &dims = layer.weights.shape();
    if (dims.size() != 2 || (prev && dims[0] != prev) ||
        layer.bias.shape().size() != 1 || layer.bias.size() != dims[1])
      throw std::invalid_argument("incompatible dense layer");
    prev = dims[1];
  }
}
void Session::run(const Tensor &input, Tensor &output, Kernel kernel) {
  if (&input == &output || input.shape().size() != 2 ||
      output.shape().size() != 2 || input.shape()[0] != output.shape()[0] ||
      input.shape()[1] != layers_.front().weights.shape()[0] ||
      output.shape()[1] != layers_.back().bias.size())
    throw std::invalid_argument("invalid network input or output");
  auto *current = &input;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const auto &layer = layers_[i];
    Tensor &next = i + 1 == layers_.size()
                       ? output
                       : pool_.acquire(i, input.shape()[0], layer.bias.size());
    matmul(*current, layer.weights, next, kernel);
    add_bias(next, layer.bias);
    if (layer.activate)
      relu(next);
    current = &next;
  }
}
} // namespace astrart
