#pragma once
#include "astra/core/tensor.h"
#include "astra/ops/projection.h"
#include <map>
#include <memory>
namespace astra::gpt {
struct Config {
  size_t capacity, width, heads, layers, vocab;
  Precision precision = Precision::FP32;
};
struct Parameter {
  Shape shape;
  std::vector<float> values;
};
using Weights = std::map<std::string, Parameter>;
struct Stats {
  size_t position, bucket, plans, kv_bytes, workspace_bytes, projection_bytes;
};
class Decoder {
  friend class PagedDecoder;
  struct State;
  std::unique_ptr<State> state;
  explicit Decoder(std::unique_ptr<State>);

public:
  ~Decoder();
  Decoder(Decoder &&) noexcept;
  static Result<Decoder> create(Config, Weights, std::vector<size_t> buckets);
  Status prefill(Span<const int> ids, Span<float> logits, int pad = 0);
  Status decode(int token, Span<float> logits);
  void reset();
  Stats stats() const;
  size_t vocab() const;
  size_t capacity() const;
};
} // namespace astra::gpt
