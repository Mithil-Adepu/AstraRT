#include "astra/gpt/pages.h"
#include <algorithm>
#include <numeric>
#include <stdexcept>
namespace astra::gpt {
PageDirectory::PageDirectory(size_t span, size_t count, size_t capacity)
    : span_(span), limit_(capacity) {
  if (!span || !count || span > capacity || count > SIZE_MAX / span)
    throw std::invalid_argument("invalid KV pool geometry");
  refs_.resize(count);
  free_.resize(count);
  std::iota(free_.rbegin(), free_.rend(), size_t{0});
}
void PageDirectory::extend(Entry &entry, size_t length) {
  // All metadata storage was reserved before publishing the sequence.
  while (entry.pages.size() < required(length)) {
    size_t page = free_.back();
    free_.pop_back();
    ASTRA_ASSERT(!refs_[page]);
    refs_[page] = 1;
    entry.pages.push_back(page);
  }
  entry.length = length;
}
Result<SequenceId> PageDirectory::create(size_t n) {
  using R = Result<SequenceId>;
  if (!n || n > limit_)
    return R::err({Code::ShapeMismatch, "invalid prompt length"});
  if (!next_ || required(n) > free_.size())
    return R::err({Code::OOM, "KV pool exhausted"});
  try {
    Entry e;
    e.pages.reserve(std::min(required(limit_), refs_.size()));
    auto it = entries_.emplace(next_, std::move(e)).first;
    extend(it->second, n);
    return R::ok(next_++);
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "KV metadata"});
  }
}
Result<SequenceId> PageDirectory::fork(SequenceId id) {
  using R = Result<SequenceId>;
  auto it = entries_.find(id);
  if (it == entries_.end() || it->second.length % span_)
    return R::err({Code::BadFormat, "fork requires a complete prefix"});
  if (!next_)
    return R::err({Code::OOM, "sequence IDs exhausted"});
  try {
    Entry child = it->second;
    child.pages.reserve(std::min(required(limit_), refs_.size()));
    entries_.emplace(next_, std::move(child));
    for (auto page : it->second.pages)
      ++refs_[page];
    return R::ok(next_++);
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "KV metadata"});
  }
}
Status PageDirectory::append(SequenceId id) {
  auto it = entries_.find(id);
  if (it == entries_.end())
    return {Code::BadFormat, "unknown sequence"};
  auto &e = it->second;
  if (e.length == limit_)
    return {Code::ShapeMismatch, "context full"};
  if (e.length % span_ == 0 && free_.empty())
    return {Code::OOM, "KV pool exhausted"};
  extend(e, e.length + 1);
  return {};
}
Status PageDirectory::release(SequenceId id) {
  auto it = entries_.find(id);
  if (it == entries_.end())
    return {Code::BadFormat, "unknown sequence"};
  for (auto p : it->second.pages) {
    ASTRA_ASSERT(refs_[p]);
    if (--refs_[p] == 0)
      free_.push_back(p);
  }
  entries_.erase(it);
  return {};
}
size_t PageDirectory::length(SequenceId id) const {
  auto it = entries_.find(id);
  return it == entries_.end() ? 0 : it->second.length;
}
Span<const size_t> PageDirectory::table(SequenceId id) const {
  return entries_.at(id).pages;
}
PoolStats PageDirectory::stats() const {
  size_t tokens = 0, tail = 0;
  for (auto &kv : entries_) {
    tokens += kv.second.length;
    tail += kv.second.pages.size() * span_ - kv.second.length;
  }
  return {span_, refs_.size(), free_.size(), entries_.size(), tokens, tail};
}
bool PageDirectory::consistent() const {
  std::vector<size_t> counts(refs_.size());
  std::vector<SequenceId> last(refs_.size());
  for (auto p : free_) {
    if (p >= refs_.size() || refs_[p] || counts[p]++)
      return false;
  }
  for (const auto &[id, e] : entries_) {
    if (!id || !e.length || e.length > limit_ ||
        e.pages.size() != required(e.length))
      return false;
    for (auto p : e.pages) {
      if (p >= refs_.size() || !refs_[p] || last[p] == id)
        return false;
      last[p] = id;
      ++counts[p];
    }
    if (e.length % span_ && refs_[e.pages.back()] != 1)
      return false;
  }
  for (size_t p = 0; p < counts.size(); ++p)
    if (counts[p] != (refs_[p] ? refs_[p] : 1))
      return false;
  return true;
}
} // namespace astra::gpt
