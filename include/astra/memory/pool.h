#pragma once
#include "allocator.h"
#include <map>
namespace astra {
class FreeListPool final : public IAllocator {
  Block mem;
  std::map<size_t, size_t> gaps, used;

public:
  explicit FreeListPool(size_t n) : mem(block(n)) {
    if (mem)
      gaps[0] = n;
  }
  void *alloc(size_t n, size_t a = 64) override {
    if (!valid(n, a))
      return nullptr;
    for (auto [start, len] : gaps) {
      auto raw = static_cast<char *>(mem.get()) + start;
      auto pad = (-uintptr_t(raw)) & (a - 1);
      if (pad > len || n > len - pad)
        continue;
      used[start + pad] = n;
      gaps.erase(start);
      if (pad)
        gaps[start] = pad;
      if (len > n + pad)
        gaps[start + pad + n] = len - n - pad;
      track(n);
      return raw + pad;
    }
    return nullptr;
  }
  void free(void *p) override {
    if (!p)
      return;
    size_t off = uintptr_t(p) - uintptr_t(mem.get());
    auto it = used.find(off);
    ASTRA_ASSERT(it != used.end());
    auto len = it->second;
    used.erase(it);
    s.live -= len;
    ++s.n_free;
    auto after = gaps.lower_bound(off);
    if (after != gaps.begin()) {
      auto before = std::prev(after);
      if (before->first + before->second == off) {
        off = before->first;
        len += before->second;
        gaps.erase(before);
      }
    }
    if (after != gaps.end() && off + len == after->first) {
      len += after->second;
      gaps.erase(after);
    }
    gaps[off] = len;
  }
  double external_frag() const {
    size_t total = 0, largest = 0;
    for (auto &gap : gaps) {
      total += gap.second;
      largest = std::max(largest, gap.second);
    }
    return total ? 1. - double(largest) / total : 0;
  }
};
} // namespace astra
