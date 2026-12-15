#pragma once
#include "astrart/tensor.hpp"
namespace astrart {
void matmul(const Tensor &a, const Tensor &b, Tensor &out);
void add_bias(Tensor &x, const Tensor &bias);
void relu(Tensor &x);
} // namespace astrart
