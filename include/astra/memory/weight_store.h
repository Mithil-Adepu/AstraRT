#pragma once
#include "astra/graph/graph.h"
#include "astra/memory/allocator.h"
#include <sys/mman.h>
namespace astra {
struct PackSpec {
  int NR, KC;
};
struct PackedB {
  const float *data = nullptr;
  int64_t K, N;
  int NR, KC;
  bool trans;
};
class WeightStore {
  struct Unmap {
    size_t n;
    void operator()(void *p) const { munmap(p, n); }
  };
  std::unique_ptr<void, Unmap> mapping{nullptr, Unmap{0}};
  std::vector<const void *> raw_;

  std::vector<Block> packed_buffers_;
  std::vector<PackedB> packed_;

public:
  void own_constant(int id, Block b) {
    raw_.at(id) = b.get();
    packed_buffers_.push_back(std::move(b));
  }
  Status prepack(const Graph &, const PackSpec &);
  const PackedB *get_packed(int id) const {
    return packed_.empty() || !packed_.at(id).data ? nullptr : &packed_[id];
  }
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
