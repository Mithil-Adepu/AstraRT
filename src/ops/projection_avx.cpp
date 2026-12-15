#include "astra/ops/projection.h"
#include <immintrin.h>
namespace astra {
namespace {
// Widen a vector once for up to four input rows. The FP32 output rows
// double as accumulators, keeping weight traffic sequential for decode.
template <Precision mode, int rows>
void kernel(const Projection &matrix, const float *x, float *y, size_t k,
            size_t n, const uint16_t *half, const int8_t *codes,
            const float *scales) {
  std::fill_n(y, rows * n, 0.f);
  for (size_t p = 0; p < k; p++) {
    __m256 a[rows];
    for (int r = 0; r < rows; r++)
      a[r] = _mm256_set1_ps(x[r * k + p]);
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
      size_t offset = p * n + j;
      __m256 weights;
      if constexpr (mode == Precision::INT8) {
        auto q =
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(codes + offset));
        weights = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),
                                _mm256_loadu_ps(scales + j));
      } else {
        auto h =
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(half + offset));
        if constexpr (mode == Precision::FP16)
          weights = _mm256_cvtph_ps(h);
        else
          weights = _mm256_castsi256_ps(
              _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
      }
      for (int r = 0; r < rows; r++) {
        float *o = y + r * n + j;
        _mm256_storeu_ps(o, _mm256_fmadd_ps(a[r], weights, _mm256_loadu_ps(o)));
      }
    }
    for (; j < n; j++) {
      float weight = matrix.weight(p * n + j);
      for (int r = 0; r < rows; r++)
        y[r * n + j] += x[r * k + p] * weight;
    }
  }
}
} // namespace
void Projection::vector_apply(const float *x, float *y, size_t rows) const {
  auto run = [&](auto tag) {
    constexpr auto mode = decltype(tag)::value;
    size_t i = 0;
    for (; i + 4 <= rows; i += 4)
      kernel<mode, 4>(*this, x + i * k_, y + i * n_, k_, n_, half_.data(),
                      codes_.data(), scales_.data());
    for (; i < rows; i++)
      kernel<mode, 1>(*this, x + i * k_, y + i * n_, k_, n_, half_.data(),
                      codes_.data(), scales_.data());
  };
  switch (mode_) {
  case Precision::FP16:
    return run(std::integral_constant<Precision, Precision::FP16>{});
  case Precision::BF16:
    return run(std::integral_constant<Precision, Precision::BF16>{});
  case Precision::INT8:
    return run(std::integral_constant<Precision, Precision::INT8>{});
  default:
    ASTRA_ASSERT(false);
  }
}
} // namespace astra
