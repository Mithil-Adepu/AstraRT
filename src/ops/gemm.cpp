#include "astra/ops/gemm.h"
#include <omp.h>
#include <string_view>
namespace astra {
void blocked(const Gemm &, int);
bool avx2() {
#ifdef ASTRA_X86
  const char *force = std::getenv("ASTRA_FORCE_ISA");
  return (!force || std::string_view(force) == "avx2" ||
          std::string_view(force) == "avx512") &&
         __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}
void gemm(const Gemm &g, int version) {
  if (version == 6) {
    ASTRA_ASSERT(g.threads > 0);
    size_t mc = g.tile.mc;
    ASTRA_ASSERT(mc > 0);
#pragma omp parallel for schedule(static)                                      \
    num_threads(g.threads) if (g.threads > 1 && !omp_in_parallel())
    for (size_t i = 0; i < g.m; i += mc) {
      Gemm part = g;
      part.a += i * g.k;
      part.c += i * g.n;
      part.m = std::min(mc, g.m - i);
      blocked(part, 5);
    }
    return;
  }
  if (version >= 3 && version <= 5)
    return blocked(g, version);
  ASTRA_ASSERT(version == 1 || version == 2);
  for (size_t i = 0; i < g.m; i++) {
    if (version == 1) {
      for (size_t j = 0; j < g.n; ++j) {
        float acc = 0;
        for (size_t p = 0; p < g.k; p++)
          acc += g.a[i * g.k + p] * g.right(p, j);
        g.c[i * g.n + j] = g.finish(acc, j);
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
          g.c[i * g.n + col + j] = g.finish(acc[j], col + j);
      }
    }
  }
}
} // namespace astra
