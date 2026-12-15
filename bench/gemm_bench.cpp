#include "astra/ops/gemm.h"
#include "harness.h"
#include <cstdio>
#include <random>
int main(int argc, char **argv) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1, 1);
  puts("n,version,threads,iters,median_us,p95_us,cv,attempts,gflops");
  for (size_t n = 64; n <= 2048; n *= 2) {
    std::vector<float> a(n * n), b(n * n), c(n * n);
    for (auto &x : a)
      x = dist(rng);
    for (auto &x : b)
      x = dist(rng);
    for (int v = 1; v <= 4; v++) {
      if (argc > 1 && std::atoi(argv[1]) != v)
        continue;
      int count = n >= 1024 ? 3 : 11;
      auto s = bench::measure(count, [&] {
        astra::gemm({a.data(), b.data(), c.data(), n, n, n}, v);
        return c.data();
      });
      printf("%zu,V%d,1,%d,%.4f,%.4f,%.2f,%d,%.4f\n", n, v, count, s.median,
             s.p95, s.cv, s.attempts, 2. * n * n * n / s.median / 1000);
      fflush(stdout);
    }
  }
}
