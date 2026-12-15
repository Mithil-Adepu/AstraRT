#pragma once
#include "gemm.h"
namespace astra {
enum class Precision { FP32, FP16, BF16, INT8 };
bool projection_simd();
class Projection {
  size_t k_, n_;
  Precision mode_;
  std::vector<float> full_, scales_;
  std::vector<int8_t> codes_;
  std::vector<uint16_t> half_;
  void vector_apply(const float *, float *, size_t) const;

public:
  // Input-major [K,N]. Takes ownership of the source buffer at load time.
  Projection(std::vector<float> source, size_t k, size_t n, Precision mode);
  size_t storage_bytes() const;
  float weight(size_t index) const;
  void apply(const float *x, float *y, size_t rows, Act act = Act::None,
             bool decode = false) const;
};
} // namespace astra
