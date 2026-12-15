#include "astra/gpt/pages.h"
#include <algorithm>
#include <numeric>
#include <stdexcept>
namespace astra::gpt {
PageDirectory::PageDirectory(size_t span, size_t count, size_t capacity)
    : span_(span), limit_(capacity) {
  if (!span || !count || span > capacity || count > SIZE_MAX / span)
    throw std::invalid_argument("invalid KV pool geometry");
  owner_.resize(count);
  free_.resize(count);
  std::iota(free_.rbegin(), free_.rend(), size_t{0});
}
void PageDirectory::extend(SequenceId id, Entry &entry, size_t length) {
  // All metadata storage was reserved before publishing the sequence.
  while (entry.pages.size() < required(length)) {
    size_t page = free_.back();
    free_.pop_back();
    ASTRA_ASSERT(!owner_[page]);
    owner_[page] = id;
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
    e.pages.reserve(std::min(required(limit_), owner_.size()));
    auto it = entries_.emplace(next_, std::move(e)).first;
    extend(next_, it->second, n);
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
  extend(id, e, e.length + 1);
  return {};
}
Status PageDirectory::release(SequenceId id) {
  auto it = entries_.find(id);
  if (it == entries_.end())
    return {Code::BadFormat, "unknown sequence"};
  for (auto p : it->second.pages) {
    ASTRA_ASSERT(owner_[p] == id);
    owner_[p] = 0;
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
  size_t tokens = 0;
  for (auto &kv : entries_)
    tokens += kv.second.length;
  return {span_,        owner_.size(),
          free_.size(), entries_.size(),
          tokens,       (owner_.size() - free_.size()) * span_ - tokens};
}
bool PageDirectory::consistent() const {
  std::vector<bool> seen(owner_.size());
  for (auto p : free_) {
    if (p >= seen.size() || seen[p] || owner_[p])
      return false;
    seen[p] = true;
  }
  for (const auto &[id, e] : entries_) {
    if (!id || !e.length || e.length > limit_ ||
        e.pages.size() != required(e.length))
      return false;
    for (auto p : e.pages) {
      if (p >= seen.size() || seen[p] || owner_[p] != id)
        return false;
      seen[p] = true;
    }
  }
  return std::all_of(seen.begin(), seen.end(), [](bool x) { return x; });
}
} // namespace astra::gpt
