#pragma once
#include "astra/core/span.h"
#include "astra/core/status.h"
#include <cstdint>
#include <map>
namespace astra::gpt {
using SequenceId = uint64_t;
struct PoolStats {
  size_t block_tokens, blocks, free_blocks, active, tokens, tail_tokens;
};
// Internal block directory. The owning runtime serializes every transaction
// and retains its lock while any table is borrowed by a kernel.
class PageDirectory {
  struct Entry {
    size_t length = 0;
    std::vector<size_t> pages;
  };
  size_t span_, limit_;
  std::vector<size_t> free_;
  std::vector<size_t> refs_;
  std::map<SequenceId, Entry> entries_;
  SequenceId next_ = 1;
  size_t required(size_t n) const { return n / span_ + (n % span_ != 0); }
  void extend(Entry &, size_t);

public:
  PageDirectory(size_t block_tokens, size_t blocks, size_t capacity);
  Result<SequenceId> create(size_t length);
  Result<SequenceId> fork(SequenceId);
  Status append(SequenceId);
  Status release(SequenceId);
  size_t length(SequenceId) const;
  Span<const size_t> table(SequenceId) const;
  PoolStats stats() const;
  bool consistent() const;
};
} // namespace astra::gpt
