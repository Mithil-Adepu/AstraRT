#pragma once
#include "astra/core/node.h"
#include <cmath>
namespace astra {
bool avx2();
inline float gelu(float x, int approx) {
  return .5f * x *
         (1 + (approx ? std::tanh(.79788456f * (x + .044715f * x * x * x))
                      : std::erf(x * .70710678f)));
}
struct Tile {
  size_t mc = 48, kc = 64, nc = 96, mr = 6, nr = 16;
};
struct Gemm {
  const float *a, *b;
  float *c;
  size_t m, n, k;
  bool trans = false;
  float alpha = 1;
  const float *bias = nullptr;
  Act act = Act::None;
  int approx = 0;
  Tile tile = avx2() ? Tile{64, 64, 128, 6, 16} : Tile{};
  int threads = 1;
  const float *packed = nullptr;
  float finish(float sum, size_t j) const {
    float x = alpha * sum + (bias ? bias[j] : 0.f);
    return act == Act::Relu   ? std::max(x, 0.f)
           : act == Act::Gelu ? gelu(x, approx)
                              : x;
  }
  float right(size_t p, size_t j) const {
    return b[trans ? j * k + p : p * n + j];
  }
};
void gemm(const Gemm &, int version = 2);
} // namespace astra
