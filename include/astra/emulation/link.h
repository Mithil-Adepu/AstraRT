#pragma once
#include <cstddef>
namespace astra::emulation {
// Synchronous, non-overlapping transfers. Decimal GB/s equals bytes/ns.
class Link {
  double rate_;

public:
  explicit Link(double gb_s);
  double copy(void *dst, const void *src, size_t bytes) const;
};
} // namespace astra::emulation
