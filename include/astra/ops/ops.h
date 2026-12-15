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
namespace astra {
inline void softmax(const float *x, float *y, size_t n) {
  float high = *std::max_element(x, x + n);
  double sum = 0;
  for (size_t i = 0; i < n; i++) {
    y[i] = std::exp(x[i] - high);
    sum += y[i];
  }
  for (size_t i = 0; i < n; i++)
    y[i] /= sum;
}
inline void layernorm(const float *x, const float *gamma, const float *beta,
                      float *y, size_t n, double eps) {
  double mean = 0, var = 0;
  for (size_t i = 0; i < n; i++)
    mean += x[i];
  mean /= n;
  for (size_t i = 0; i < n; i++)
    var += (x[i] - mean) * (x[i] - mean);
  double inv = 1 / std::sqrt(var / n + eps);
  for (size_t i = 0; i < n; i++)
    y[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
}
} // namespace astra
