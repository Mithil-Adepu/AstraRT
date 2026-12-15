#include "astra/ops/gemm.h"
namespace astra {
void blocked(const Gemm &, bool);
void gemm(const Gemm &g, int version) {
  if (version == 3 || version == 4)
    return blocked(g, version == 4);
  ASTRA_ASSERT(version == 1 || version == 2);
  for (size_t i = 0; i < g.m; i++) {
    if (version == 1) {
      for (size_t j = 0; j < g.n; ++j) {
        float acc = 0;
        for (size_t p = 0; p < g.k; p++)
          acc += g.a[i * g.k + p] * g.right(p, j);
        g.c[i * g.n + j] = g.alpha * acc;
      }
    } else {
      // Bounded row accumulators keep C output-only, including for wide rows.
      constexpr size_t width = 2048;
      for (size_t col = 0; col < g.n; col += width) {
        float acc[width];
        auto count = std::min(width, g.n - col);
        std::fill_n(acc, count, 0.f);
        for (size_t p = 0; p < g.k; p++) {
          float a = g.a[i * g.k + p];
          for (size_t j = 0; j < count; j++)
            acc[j] += a * g.right(p, col + j);
        }
        for (size_t j = 0; j < count; j++)
          g.c[i * g.n + col + j] = g.alpha * acc[j];
      }
    }
  }
}
} // namespace astra
