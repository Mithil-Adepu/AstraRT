#pragma once
#include "astrart/tensor.hpp"
namespace astrart {
enum class Kernel { Reference, Tiled };
void matmul(const Tensor &a, const Tensor &b, Tensor &out,
            Kernel kernel = Kernel::Tiled);
void add_bias(Tensor &x, const Tensor &bias);
void relu(Tensor &x);
} // namespace astrart
