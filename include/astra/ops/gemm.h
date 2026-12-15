#pragma once
#include "astra/core/tensor.h"
namespace astra {
enum class Act { None, Relu, Gelu };
struct Gemm {
  const float *a, *b;
  float *c;
  size_t m, n, k;
  bool trans = false;
  float alpha = 1;
  const float *bias = nullptr;
  Act act = Act::None;
  int approx = 0;
  float right(size_t p, size_t j) const {
    return b[trans ? j * k + p : p * n + j];
  }
};
void gemm(const Gemm &, int version = 2);
} // namespace astra
