#pragma once
#include "astra/ops/gemm.h"
namespace astra {
inline void add(const float *x, const float *y, float *z, size_t n,
                size_t width) {
  for (size_t i = 0; i < n; i += width)
    for (size_t j = 0; j < width; ++j)
      z[i + j] = x[i + j] + y[j];
}
inline void relu(const float *x, float *y, size_t n) {
  for (size_t i = 0; i < n; ++i)
    y[i] = std::max(x[i], 0.f);
}
} // namespace astra
