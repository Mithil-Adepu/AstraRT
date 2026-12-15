#pragma once
#include "decoder.h"
#include "pages.h"
namespace astra::gpt {
struct PagedStats {
  PoolStats pool;
  size_t kv_bytes, workspace_bytes, projection_bytes;
};
class PagedDecoder {
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit PagedDecoder(std::unique_ptr<Impl>);

public:
  PagedDecoder(PagedDecoder &&) noexcept;
  ~PagedDecoder();
  static Result<PagedDecoder> create(Config, Weights,
                                     std::vector<size_t> buckets,
                                     size_t block_tokens, size_t blocks);
  Result<SequenceId> start(Span<const int> prompt, Span<float> logits,
                           int pad = 0);
  Result<SequenceId> fork(SequenceId);
  size_t capacity() const;
  Status append_batch(Span<const SequenceId>, Span<const int>, Span<float>);
  Status append(SequenceId, int token, Span<float> logits);
  Status release(SequenceId);
  PagedStats stats() const;
  bool consistent() const;
  size_t vocab() const;
};
} // namespace astra::gpt
