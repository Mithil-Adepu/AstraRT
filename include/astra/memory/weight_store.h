#pragma once
#include "astra/graph/graph.h"
#include "astra/memory/allocator.h"
#include <sys/mman.h>
namespace astra {
class WeightStore {
  struct Unmap {
    size_t n;
    void operator()(void *p) const { munmap(p, n); }
  };
  std::unique_ptr<void, Unmap> mapping{nullptr, Unmap{0}};
  std::vector<const void *> raw_;

public:
  void remap(const std::vector<int> &ids) {
    std::vector<const void *> refs;
    for (int i : ids)
      refs.push_back(get(i));
    raw_ = std::move(refs);
  }
  static Result<WeightStore> load(const std::string &, const Graph &);
  const void *get(int id) const { return raw_.at(id); }
};
} // namespace astra
