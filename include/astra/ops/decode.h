#pragma once
#include "astra/core/span.h"
namespace astra {
// Rows have width elements. Normalize the updated residual into a separate
// buffer.
void add_norm(float *residual, const float *delta, const float *gamma,
              const float *beta, float *normalized, size_t rows, size_t width);
inline constexpr size_t attention_tile = 32;
// One query row, with keys and values laid out as [capacity, heads, head_dim].
void online_attention(const float *query, const float *keys,
                      const float *values, float *context, size_t valid,
                      size_t width, size_t heads, Span<const size_t> tiles);
} // namespace astra
