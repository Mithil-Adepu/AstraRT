#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <vector>
namespace bench {
struct Stats {
  double median, p95, cv;
  int attempts;
};
template <class F> Stats measure(int count, F f) {
  using Clock = std::chrono::steady_clock;
  std::vector<double> t(count);
  f();
  for (int attempt = 1;; attempt++) {
    for (double &v : t) {
      auto start = Clock::now();
      auto p = f();
      asm volatile("" ::"r"(p) : "memory");
      v = std::chrono::duration<double, std::micro>(Clock::now() - start)
              .count();
    }
    std::sort(t.begin(), t.end());
    double avg = std::accumulate(t.begin(), t.end(), 0.) / count, var = 0;
    for (double x : t)
      var += (x - avg) * (x - avg);
    double cv = 100 * std::sqrt(var / count) / avg;
    if (cv <= 5 || attempt == 2)
      return {(t[count / 2] + t[(count - 1) / 2]) / 2,
              t[std::ceil(.95 * count) - 1], cv, attempt};
  }
}
} // namespace bench
