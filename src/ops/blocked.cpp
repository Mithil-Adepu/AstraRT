#include "astra/ops/gemm.h"
namespace astra {
void panel(const float *, const float *, float *, size_t, size_t, size_t, Tile);
void finish_row(const Gemm &, const float *, float *, size_t, size_t);
void blocked(const Gemm &g, int version) {
  bool pack = version >= 4;
#ifdef ASTRA_X86
  bool simd = version >= 5 && avx2();
#endif
  auto [mc, kc, nc, mr, nr] = g.tile;
  ASTRA_ASSERT(mc && mc <= 64 && nc && nc <= 128 && kc && kc <= 128 && mr &&
               nr);
  alignas(64) float pa[64 * 128], pb[128 * 128], acc[64 * 128];
  for (size_t col = 0; col < g.n; col += nc)
    for (size_t row = 0; row < g.m; row += mc) {
      auto m = std::min(mc, g.m - row), n = std::min(nc, g.n - col);
      std::fill_n(acc, m * n, 0.f);
      for (size_t t = 0; t < g.k; t += kc) {
        auto k = std::min(kc, g.k - t);
        if (pack) {
          if (!g.packed)
            for (size_t p = 0; p < k; ++p)
              for (size_t j = 0; j < n; ++j)
                pb[p * n + j] = g.right(t + p, col + j);
          for (size_t i = 0; i < m; ++i)
            std::copy_n(g.a + (row + i) * g.k + t, k, pa + i * k);
        }
#ifdef ASTRA_X86
        if (simd) {
          panel(pa, g.packed ? g.packed + col * g.k + t * n : pb, acc, m, n, k,
                g.tile);
          continue;
        }
#endif
        for (size_t c = 0; c < n; c += nr)
          for (size_t r = 0; r < m; r += mr)
            for (size_t i = r; i < std::min(m, r + mr); i++)
              for (size_t p = 0; p < k; p++) {
                float a = pack ? pa[i * k + p] : g.a[(row + i) * g.k + t + p];
                for (size_t j = c; j < std::min(n, c + nr); j++)
                  acc[i * n + j] +=
                      a *
                      (pack ? (g.packed ? g.packed[col * g.k + (t + p) * n + j]
                                        : pb[p * n + j])
                            : g.right(t + p, col + j));
              }
      }
      for (size_t i = 0; i < m; i++) {
#ifdef ASTRA_X86
        if (simd) {
          finish_row(g, acc + i * n, g.c + (row + i) * g.n + col, col, n);
          continue;
        }
#endif
        for (size_t j = 0; j < n; j++)
          g.c[(row + i) * g.n + col + j] = g.finish(acc[i * n + j], col + j);
      }
    }
}
} // namespace astra
