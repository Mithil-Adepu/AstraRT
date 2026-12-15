#include "astra/ops/gemm.h"
#include "harness.h"
#include <cstdio>
#include <random>
int main(int argc, char **argv) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1, 1);
  puts("n,version,threads,iters,median_us,p95_us,cv,attempts,gflops");
  size_t dim = argc > 2 ? std::stoul(argv[2]) : 0;
  for (size_t n = dim ? dim : 64; n <= (dim ? dim : 2048); n *= 2) {
    std::vector<float> a(n * n), b(n * n), c(n * n);
    for (auto &x : a)
      x = dist(rng);
    for (auto &x : b)
      x = dist(rng);
    for (int v = 1; v <= 6; v++) {
      if (argc > 1 && std::atoi(argv[1]) != v)
        continue;
      int count = n >= 1024 ? 3 : 11;
      astra::Gemm g{a.data(), b.data(), c.data(), n, n, n};
      if (v == 6 && argc == 4)
        g.threads = std::stoi(argv[3]);
      if (argc == 8)
        g.tile = {std::stoul(argv[3]), std::stoul(argv[4]), std::stoul(argv[5]),
                  std::stoul(argv[6]), std::stoul(argv[7])};
      auto s = bench::measure(count, [&] {
        astra::gemm(g, v);
        return c.data();
      });
      printf("%zu,V%d,%d,%d,%.4f,%.4f,%.2f,%d,%.4f\n", n, v, g.threads, count,
             s.median, s.p95, s.cv, s.attempts,
             2. * n * n * n / s.median / 1000);
      fflush(stdout);
    }
  }
}
