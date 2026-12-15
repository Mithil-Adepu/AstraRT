#pragma once
#include "astra/core/span.h"
namespace astra {
// Rows have width elements. Normalize the updated residual into a separate
// buffer.
void add_norm(float *residual, const float *delta, const float *gamma,
              const float *beta, float *normalized, size_t rows, size_t width);
inline constexpr size_t attention_tile = 32;
struct KVLayout {
  Span<const size_t> pages{};
  size_t block_tokens = 0;
  size_t row(size_t position) const {
    if (!block_tokens)
      return position;
    return pages[position / block_tokens] * block_tokens +
           position % block_tokens;
  }
};
// One query row, with keys and values laid out as [capacity, heads, head_dim].
void online_attention(const float *query, const float *keys,
                      const float *values, float *context, size_t valid,
                      size_t width, size_t heads, Span<const size_t> tiles,
                      KVLayout layout = {});
} // namespace astra
