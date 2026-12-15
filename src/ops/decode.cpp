#include "astra/ops/decode.h"
#include "astra/core/assert.h"
#include <algorithm>
#include <cmath>
#include <limits>
namespace astra {
void add_norm(float *x, const float *delta, const float *gamma,
              const float *beta, float *out, size_t rows, size_t width) {
  for (size_t r = 0; r < rows; r++, x += width, delta += width, out += width) {
    double sum = 0, squares = 0;
    for (size_t j = 0; j < width; j++) {
      x[j] += delta[j];
      sum += x[j];
      squares += double(x[j]) * x[j];
    }
    const double mean = sum / width;
    double variance = squares / width - mean * mean;
    // Recover small variance accurately for rows with a large common offset.
    if (variance < 1e-8 * mean * mean) {
      variance = 0;
      for (size_t j = 0; j < width; j++)
        variance += (x[j] - mean) * (x[j] - mean);
      variance /= width;
    }
    const double inv = 1 / std::sqrt(variance + 1e-5);
    for (size_t j = 0; j < width; j++)
      out[j] = (x[j] - mean) * inv * gamma[j] + beta[j];
  }
}
template <bool Paged>
static void reduce_attention(const float *q, const float *k, const float *v,
                             float *out, size_t valid, size_t width,
                             size_t heads, Span<const size_t> tiles,
                             KVLayout layout) {
  ASTRA_ASSERT(valid && heads && width && width % heads == 0);
  constexpr size_t tile = attention_tile;
  const size_t d = width / heads;
  const float scale = 1 / std::sqrt(float(d));
  std::fill_n(out, width, 0.f);
  for (size_t h = 0; h < width; h += d) {
    float high = -std::numeric_limits<float>::infinity(), sum = 0;
    for (size_t base : tiles) {
      if (base >= valid)
        break;
      const size_t n = std::min(tile, valid - base);
      float scores[tile], next = high;
      size_t offsets[tile];
      for (size_t i = 0; i < n; i++) {
        // A tile can cross several non-adjacent pages. Resolve each row once.
        offsets[i] = (Paged ? layout.row(base + i) : base + i) * width + h;
        const auto *key = k + offsets[i];
        float dot = 0;
        for (size_t j = 0; j < d; j++)
          dot += q[h + j] * key[j];
        scores[i] = dot * scale;
        next = std::max(next, scores[i]);
      }
      // Rescale both accumulated quantities before incorporating this tile.
      float correction = std::exp(high - next);
      sum *= correction;
      for (size_t j = 0; j < d; j++)
        out[h + j] *= correction;
      for (size_t i = 0; i < n; i++) {
        float p = std::exp(scores[i] - next);
        sum += p;
        const auto *value = v + offsets[i];
        for (size_t j = 0; j < d; j++)
          out[h + j] += p * value[j];
      }
      high = next;
    }
    for (size_t j = 0; j < d; j++)
      out[h + j] /= sum;
  }
}
void online_attention(const float *q, const float *k, const float *v,
                      float *out, size_t valid, size_t width, size_t heads,
                      Span<const size_t> tiles, KVLayout layout) {
  auto kernel =
      layout.block_tokens ? reduce_attention<true> : reduce_attention<false>;
  kernel(q, k, v, out, valid, width, heads, tiles, layout);
}
} // namespace astra
