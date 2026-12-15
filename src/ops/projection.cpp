#include "astra/ops/projection.h"
#include <cstring>
#include <limits>
#include <stdexcept>
#ifdef ASTRA_X86
#include <cpuid.h>
#endif
namespace astra {
bool projection_simd() {
#ifdef ASTRA_X86
  // The entire SIMD translation unit may use F16C, even for other modes.
  static const bool f16c = []() {
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
  }();
  return avx2() && f16c;
#else
  return false;
#endif
}
namespace {
template <class To, class From> To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}
// Round to nearest, ties to even, including the subnormal boundary.
uint16_t binary16(uint32_t u) {
  uint32_t sign = (u >> 16) & 0x8000;
  int exponent = int((u >> 23) & 255) - 127;
  if (exponent < -25)
    return sign;
  if (exponent > 15)
    throw std::invalid_argument("FP16 overflow");
  uint32_t significand = (u & 0x7fffff) | 0x800000;
  int shift = 13 + std::max(0, -14 - exponent);
  uint32_t rounded = (significand + ((1u << (shift - 1)) - 1) +
                      ((significand >> shift) & 1)) >>
                     shift;
  uint32_t magnitude = (std::max(0, exponent + 14) << 10) + rounded;
  if (magnitude >= 0x7c00)
    throw std::invalid_argument("FP16 overflow");
  return sign | magnitude;
}
float widen(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000) << 16;
  uint32_t mag = h & 0x7fff;
  if (mag < 1024)
    return (sign ? -1.f : 1.f) * float(mag) * 0x1p-24f;
  return bits<float>(sign | ((mag + (112u << 10)) << 13));
}
} // namespace
Projection::Projection(std::vector<float> w, size_t k, size_t n, Precision mode)
    : k_(k), n_(n), mode_(mode) {
  if (!n || !k || k > SIZE_MAX / n || w.size() != k * n)
    throw std::invalid_argument("invalid projection shape");
  for (float x : w)
    if (!std::isfinite(x))
      throw std::invalid_argument("nonfinite projection");
  if (mode == Precision::FP32) {
    full_ = std::move(w);
    return;
  }
  if (mode == Precision::INT8) {
    scales_.resize(n);
    for (size_t i = 0; i < w.size(); ++i)
      scales_[i % n] = std::max(scales_[i % n], std::abs(w[i]));
    for (auto &a : scales_) {
      a = a == 0
              ? 1.f
              : std::max(a / 127.f, std::numeric_limits<float>::denorm_min());
      if (!std::isfinite(a * 127.f))
        throw std::invalid_argument("INT8 scale overflow");
    }
    codes_.resize(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      float q = std::round(w[i] / scales_[i % n]);
      codes_[i] = static_cast<int8_t>(std::clamp(q, -127.f, 127.f));
    }
    return;
  }
  if (mode != Precision::FP16 && mode != Precision::BF16)
    throw std::invalid_argument("unsupported precision");
  half_.reserve(w.size());
  for (float x : w) {
    uint32_t u = bits<uint32_t>(x);
    if (mode == Precision::FP16)
      half_.push_back(binary16(u));
    else {
      uint16_t b = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
      if ((b & 0x7fff) == 0x7f80)
        throw std::invalid_argument("BF16 overflow");
      half_.push_back(b);
    }
  }
}
size_t Projection::storage_bytes() const {
  return 4 * full_.size() + 2 * half_.size() + codes_.size() +
         4 * scales_.size();
}
float Projection::weight(size_t i) const {
  ASTRA_ASSERT(i < k_ * n_);
  if (mode_ == Precision::FP32)
    return full_[i];
  if (mode_ == Precision::INT8)
    return codes_[i] * scales_[i % n_];
  return mode_ == Precision::FP16 ? widen(half_[i])
                                  : bits<float>(uint32_t(half_[i]) << 16);
}
void Projection::apply(const float *x, float *y, size_t rows, Act act,
                       bool decode) const {
  if (mode_ == Precision::FP32) {
    Gemm job{x, full_.data(), y, rows, n_, k_};
    job.act = act;
    gemm(job, !decode && avx2() && std::min({rows, k_, n_}) >= 8 ? 5 : 2);
    return;
  }
#ifdef ASTRA_X86
  if (projection_simd())
    vector_apply(x, y, rows);
  else
#endif
  {
    for (size_t i = 0; i < rows; i++) {
      auto out = y + i * n_;
      std::fill_n(out, n_, 0.f);
      for (size_t p = 0; p < k_; p++)
        for (size_t j = 0; j < n_; j++)
          out[j] += x[i * k_ + p] * weight(p * n_ + j);
    }
  }
  if (act != Act::None)
    for (size_t i = 0; i < rows; i++) {
      auto out = y + i * n_;

      for (size_t j = 0; j < n_; j++)
        out[j] = act == Act::Gelu ? gelu(out[j], 0) : std::max(out[j], 0.f);
    }
}
} // namespace astra
