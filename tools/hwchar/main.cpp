#include <chrono>
#include <cstdio>
#include <omp.h>
#include <vector>
#ifdef __x86_64__
#include <immintrin.h>
__attribute__((target("avx2,fma"), noinline)) float peak(int seed) {
  __m256 a[12];
  for (int j = 0; j < 12; j++)
    a[j] = _mm256_set1_ps(seed + j);
  for (int i = 0; i < 10000000; i++)
    for (auto &v : a)
      v = _mm256_fmadd_ps(v, _mm256_set1_ps(.999999f), _mm256_set1_ps(.00001f));
  __m256 sum = _mm256_setzero_ps();
  for (auto v : a)
    sum = _mm256_add_ps(sum, v);
  return _mm256_cvtss_f32(sum);
}
#endif
int main() {
#ifdef __x86_64__
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    for (int threads : {1, omp_get_max_threads()}) {
      double start = omp_get_wtime();
      float sum = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : sum)
      for (int t = 0; t < threads; t++)
        sum += peak(t);
      if (sum <= 0)
        return 1;
      printf("fma_%d %.3f\n", threads,
             1.92 * threads / (omp_get_wtime() - start));
    }
  }
#endif
  constexpr size_t n = 1 << 26;
  std::vector<float> a(n), b(n, 2), c(n, 3);
  for (int k : {0, 1}) {
    double start = omp_get_wtime();
    for (int r = 0; r < 5; r++) {
      for (size_t i = 0; i < n; i++)
        a[i] = k ? b[i] + 1.1f * c[i] : b[i];
      asm volatile("" ::"r"(a.data()) : "memory");
    }
    printf("%s %.3f\n", k ? "triad" : "copy",
           5. * (2 + k) * 4 * n / 1e9 / (omp_get_wtime() - start));
  }
}
