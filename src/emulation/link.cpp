#include "astra/emulation/link.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
namespace astra::emulation {
Link::Link(double rate) : rate_(rate) {
  if (!std::isfinite(rate) || rate < 0.001)
    throw std::invalid_argument("link must provide at least 1 MB/s");
}
double Link::copy(void *dst, const void *src, size_t bytes) const {
  if (!bytes)
    return 0;
  using Clock = std::chrono::steady_clock;
  using Ns = std::chrono::duration<double, std::nano>;
  const Ns minimum(bytes / rate_);
  auto start = Clock::now();
  std::memcpy(dst, src, bytes);
  // Charge the slower of the real copy and the configured link. Avoid
  // sleeping for tiny transfers where scheduler overhead dominates.
  auto elapsed = Ns(Clock::now() - start);
  if (minimum - elapsed > Ns(200000))
    std::this_thread::sleep_for(minimum - elapsed - Ns(50000));
  while (elapsed < minimum)
    elapsed = Clock::now() - start;
  return elapsed.count();
}
} // namespace astra::emulation
