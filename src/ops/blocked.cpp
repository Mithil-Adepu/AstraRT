#include "astra/ops/gemm.h"
namespace astra {
void blocked(const Gemm &g, bool pack) {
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
          for (size_t p = 0; p < k; ++p)
            for (size_t j = 0; j < n; ++j)
              pb[p * n + j] = g.right(t + p, col + j);
          for (size_t i = 0; i < m; ++i)
            std::copy_n(g.a + (row + i) * g.k + t, k, pa + i * k);
        }
        for (size_t c = 0; c < n; c += nr)
          for (size_t r = 0; r < m; r += mr)
            for (size_t i = r; i < std::min(m, r + mr); i++)
              for (size_t p = 0; p < k; p++) {
                float a = pack ? pa[i * k + p] : g.a[(row + i) * g.k + t + p];
                for (size_t j = c; j < std::min(n, c + nr); j++)
                  acc[i * n + j] +=
                      a * (pack ? pb[p * n + j] : g.right(t + p, col + j));
              }
      }
      for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++)
          g.c[(row + i) * g.n + col + j] = g.alpha * acc[i * n + j];
    }
}
} // namespace astra
