#include "astra/ops/gemm.h"
#include <immintrin.h>
namespace astra {
template <int R, int V>
static void micro(const float *a, const float *b, float *acc, size_t k,
                  size_t n) {
  __m256 sums[R][V];
  for (int i = 0; i < R; i++)
    for (int j = 0; j < V; j++)
      sums[i][j] = _mm256_loadu_ps(acc + i * n + 8 * j);
  for (size_t p = 0; p < k; p++) {
    __m256 w[V];
    for (int j = 0; j < V; j++)
      w[j] = _mm256_loadu_ps(b + p * n + 8 * j);
    for (int i = 0; i < R; i++) {
      auto x = _mm256_set1_ps(a[i * k + p]);
      for (int j = 0; j < V; j++)
        sums[i][j] = _mm256_fmadd_ps(x, w[j], sums[i][j]);
    }
  }
  for (int i = 0; i < R; i++)
    for (int j = 0; j < V; j++)
      _mm256_storeu_ps(acc + i * n + 8 * j, sums[i][j]);
}
void panel(const float *a, const float *b, float *acc, size_t m, size_t n,
           size_t k, Tile tile) {
  for (size_t i = 0; i < m;) {
    size_t rows = tile.mr == 6 && i + 6 <= m ? 6 : i + 4 <= m ? 4 : 1;
    size_t j = 0;
    for (; j + 8 <= n;) {
      bool wide = tile.nr == 16 && j + 16 <= n;
      auto run = [&](auto f) { f(a + i * k, b + j, acc + i * n + j, k, n); };
      if (rows == 6)
        run(wide ? micro<6, 2> : micro<6, 1>);
      else if (rows == 4)
        run(wide ? micro<4, 2> : micro<4, 1>);
      else
        run(wide ? micro<1, 2> : micro<1, 1>);
      j += wide ? 16 : 8;
    }
    for (size_t r = i; r < i + rows; r++)
      for (size_t p = 0; p < k; p++)
        for (size_t c = j; c < n; c++)
          acc[r * n + c] += a[r * k + p] * b[p * n + c];
    i += rows;
  }
}
void finish_row(const Gemm &g, const float *acc, float *out, size_t col,
                size_t n) {
  size_t j = 0;
  if (g.act != Act::Gelu)
    for (; j + 8 <= n; j += 8) {
      auto x = _mm256_mul_ps(_mm256_loadu_ps(acc + j), _mm256_set1_ps(g.alpha));
      if (g.bias)
        x = _mm256_add_ps(x, _mm256_loadu_ps(g.bias + col + j));
      if (g.act == Act::Relu)
        x = _mm256_max_ps(_mm256_setzero_ps(), x);
      _mm256_storeu_ps(out + j, x);
    }
  for (; j < n; j++)
    out[j] = g.finish(acc[j], col + j);
}
} // namespace astra
