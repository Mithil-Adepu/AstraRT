#include "astrart/ops.hpp"
#include <algorithm>
#include <stdexcept>
namespace astrart {
using std::size_t;
void matmul(const Tensor &a, const Tensor &b, Tensor &out, Kernel kernel) {
  if (a.shape().size() != 2 || b.shape().size() != 2 ||
      a.shape()[1] != b.shape()[0])
    throw std::invalid_argument("matmul needs [M,K] and [K,N]");
  const auto m = a.shape()[0], k = a.shape()[1], n = b.shape()[1];
  if (&a == &out || &b == &out || out.shape().size() != 2 ||
      out.shape()[0] != m || out.shape()[1] != n)
    throw std::invalid_argument("expected distinct [M,N] output");
  if (kernel == Kernel::Tiled) {
    constexpr size_t tile = 32;
    std::fill_n(out.data(), out.size(), 0.f);
    // Stream contiguous rows of B and C while reusing a block across rows.
    for (size_t r = 0; r < m; r += tile)
      for (size_t c = 0; c < n; c += tile)
        for (size_t t = 0; t < k; t += tile)
          for (size_t i = r; i < std::min(m, r + tile); ++i) {
            auto *row = out.data() + i * n;
            for (size_t p = t; p < std::min(k, t + tile); ++p) {
              const auto scalar = a.data()[i * k + p];
              const auto *weights = b.data() + p * n;
              for (size_t j = c; j < std::min(n, c + tile); ++j)
                row[j] += scalar * weights[j];
            }
          }
    return;
  }
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      float sum = 0;
      for (size_t p = 0; p < k; ++p)
        sum += a.data()[i * k + p] * b.data()[p * n + j];
      out.data()[i * n + j] = sum;
    }
}
void add_bias(Tensor &x, const Tensor &bias) {
  if (x.shape().size() != 2 || bias.shape().size() != 1 ||
      bias.size() != x.shape()[1])
    throw std::invalid_argument("bias must match columns");
  for (size_t i = 0; i < x.size(); i += bias.size())
    for (size_t j = 0; j < bias.size(); ++j)
      x.data()[i + j] += bias.data()[j];
}
void relu(Tensor &x) {
  for (size_t i = 0; i < x.size(); ++i)
    x.data()[i] = std::max(x.data()[i], 0.f);
}
} // namespace astrart
