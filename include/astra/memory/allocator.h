#pragma once
#include "astra/core/assert.h"
#include <algorithm>
#include <cstdint>
#include <memory>
namespace astra {
struct AllocStats {
  size_t live = 0, peak = 0, n_alloc = 0, n_free = 0, frag_bytes = 0;
};
struct IAllocator {
  virtual void *alloc(size_t, size_t = 64) = 0;
  virtual void free(void *) = 0;
  virtual AllocStats stats() const { return s; }
  virtual ~IAllocator() = default;

protected:
  AllocStats s;
  void track(size_t n) {
    s.live += n;
    s.peak = std::max(s.peak, s.live);
    ++s.n_alloc;
  }
  static bool valid(size_t n, size_t a) {
    return n && a >= sizeof(void *) && !(a & (a - 1));
  }
};
using Block = std::unique_ptr<void, decltype(&std::free)>;
inline Block block(size_t bytes) {
  void *p = nullptr;
  if (bytes && posix_memalign(&p, 64, bytes))
    p = nullptr;
  return Block(p, std::free);
}
class SystemAllocator final : public IAllocator {
  struct Header {
    void *base;
    size_t n;
  };

public:
  void *alloc(size_t n, size_t a = 64) override {
    if (!valid(n, a) || n > SIZE_MAX - a - sizeof(Header))
      return nullptr;
    auto base = std::malloc(n + a + sizeof(Header));
    if (!base)
      return nullptr;
    auto addr = (uintptr_t(base) + sizeof(Header) + a - 1) & ~(a - 1);
    new (reinterpret_cast<void *>(addr - sizeof(Header))) Header{base, n};
    track(n);
    return reinterpret_cast<void *>(addr);
  }
  void free(void *p) override {
    if (!p)
      return;
    auto *h = reinterpret_cast<Header *>(uintptr_t(p) - sizeof(Header));
    s.live -= h->n;
    ++s.n_free;
    std::free(h->base);
  }
};
class ArenaAllocator final : public IAllocator {
  Block mem;
  size_t cap, used = 0;

public:
  explicit ArenaAllocator(size_t n) : mem(block(n)), cap(mem ? n : 0) {}
  void *alloc(size_t n, size_t a = 64) override {
    if (!valid(n, a) || !mem)
      return nullptr;
    auto p = static_cast<char *>(mem.get()) + used;
    size_t pad = (-uintptr_t(p)) & (a - 1);
    if (pad > cap - used || n > cap - used - pad)
      return nullptr;
    used += n + pad;
    track(n);
    return p + pad;
  }
  void free(void *) override {}
  void reset() {
    used = 0;
    s.live = 0;
    s.n_free = s.n_alloc;
  }
};
} // namespace astra
