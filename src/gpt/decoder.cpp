#include "astra/gpt/decoder.h"
#include "astra/gpt/paged.h"
#include "astra/ops/decode.h"
#include "astra/ops/ops.h"
#include <mutex>
#include <stdexcept>
namespace astra::gpt {
namespace {
using Buffer = std::vector<float>;
using Ptr = const float *;
struct Norm {
  Ptr gamma, beta;
};
struct Layer {
  Norm first, second;
  Projection qkv, proj, up, down;
};
enum class Stage {
  Prompt,
  Append,
  QKV,
  Attention,
  Project,
  AddNorm,
  NextNorm,
  Expand,
  Contract,
  FinalNorm,
  Logits
};
struct Step {
  Stage op;
  size_t layer;
};
struct Schedule {
  size_t limit, rows;
  // Each bucket fixes the KV iteration space. The valid prefix masks
  // a partial last tile and skips fully padded tiles without reading them.
  std::vector<size_t> tiles;
  std::vector<Step> steps;
  Schedule(size_t bucket, size_t depth, bool append)
      : limit(bucket), rows(append ? 1 : bucket) {
    for (size_t offset = 0; offset < limit; offset += attention_tile)
      tiles.push_back(offset);
    steps.push_back({append ? Stage::Append : Stage::Prompt, 0});
    for (size_t l = 0; l < depth; l++) {
      for (auto op : {Stage::QKV, Stage::Attention, Stage::Project,
                      Stage::AddNorm, Stage::Expand, Stage::Contract})
        steps.push_back({op, l});
      steps.push_back(
          {l + 1 == depth ? Stage::FinalNorm : Stage::NextNorm, l + 1});
    }
    steps.push_back({Stage::Logits, 0});
  }
};
size_t count(std::initializer_list<int64_t> dims) {
  auto s = Shape(dims);
  if (!bytes(s).ok())
    throw std::invalid_argument("GPT shape overflow");
  return numel(s).value();
}
} // namespace
struct Decoder::State {
  Config cfg;
  Weights weights;
  Ptr token, position;
  std::vector<Layer> layers;
  Norm final;
  std::vector<Schedule> prompts, appends;
  Buffer cache, workspace;
  size_t slots;
  size_t projection_bytes = 0;
  size_t cursor = 0, last_bucket = 0;
  State(Config c, Weights &&w, const std::vector<size_t> &buckets,
        size_t physical)
      : cfg(c), weights(std::move(w)), slots(physical) {
    {
      const size_t cap = c.capacity, d = c.width, h = c.heads, l = c.layers,
                   v = c.vocab;
      if (!cap || !d || !h || !l || !v || d % h ||
          std::max({cap, d, l, v}) > INT32_MAX || buckets.empty() ||
          !buckets.front() || buckets.back() != cap ||
          !std::is_sorted(buckets.begin(), buckets.end()) ||
          std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end())
        throw std::invalid_argument("invalid GPT dimensions or buckets");
    }
    if (!physical || physical > INT64_MAX)
      throw std::invalid_argument("invalid KV capacity");
    const int64_t d = c.width, t = c.capacity, l = c.layers, v = c.vocab;
    auto param = [&](std::string key, Shape shape) {
      auto it = weights.find(key);
      if (it == weights.end() || it->second.shape != shape ||
          !bytes(shape).ok() ||
          it->second.values.size() != numel(shape).value())
        throw std::invalid_argument("invalid GPT parameter " + key);
      return it->second.values.data();
    };
    auto norm = [&](std::string name) {
      return Norm{param(name + ".weight", {d}), param(name + ".bias", {d})};
    };
    auto matrix = [&](const std::string &name, Shape shape) {
      param(name, shape);
      Projection result(std::move(weights.at(name).values), shape[0], shape[1],
                        cfg.precision);
      weights.erase(name);
      projection_bytes += result.storage_bytes();
      return result;
    };
    token = param("token.weight", {v, d});
    position = param("position.weight", {t, d});
    final = norm("final");
    for (size_t i = 0; i < c.layers; i++) {
      auto prefix = "blocks." + std::to_string(i) + ".";
      layers.push_back({norm(prefix + "ln1"), norm(prefix + "ln2"),
                        matrix(prefix + "qkv.weight", {d, 3 * d}),
                        matrix(prefix + "proj.weight", {d, d}),
                        matrix(prefix + "up.weight", {d, 4 * d}),
                        matrix(prefix + "down.weight", {4 * d, d})});
    }
    cache.resize(count({l, 2, int64_t(slots), d}));
    workspace.resize(count({8, t, d}));
    for (auto n : buckets) {
      prompts.emplace_back(n, c.layers, false);
      appends.emplace_back(n, c.layers, true);
    }
  }
  Status run(bool append, Span<const int> ids, Span<float> out, int pad,
             PageDirectory *pool = nullptr, SequenceId *seq = nullptr,
             size_t span = 0) {
    const size_t cap = cfg.capacity, v = cfg.vocab;
    const size_t start = append ? (pool ? pool->length(*seq) : cursor) : 0;
    if (append && pool && !start)
      return {Code::BadFormat, "unknown sequence"};
    if (!ids.size() || ids.size() > cap - start || (append && !start) ||
        out.size() != v)
      return {Code::ShapeMismatch, "invalid sequence length, state or output"};
    auto valid = [&](int id) { return id >= 0 && size_t(id) < v; };
    if (!valid(pad) || !std::all_of(ids.begin(), ids.end(), valid))
      return {Code::BadFormat, "token outside vocabulary"};
    // Reserve before touching any KV rows. Execution below is allocation-free.
    KVLayout layout;
    if (pool) {
      if (append) {
        auto s = pool->append(*seq);
        if (!s.ok())
          return s;
      } else {
        auto id = pool->create(ids.size());
        if (!id.ok())
          return id.status();
        *seq = id.take();
      }
      layout = {pool->table(*seq), span};
    }
    auto &plans = append ? appends : prompts;
    const auto &plan = *std::lower_bound(
        plans.begin(), plans.end(), start + ids.size(),
        [](const Schedule &p, size_t n) { return p.limit < n; });
    compute(plan, ids, out, pad, start, layout);
    if (!pool) {
      cursor = start + ids.size();
      last_bucket = plan.limit;
    }
    return {};
  }
  struct Row {
    size_t position;
    KVLayout layout;
  };
  void compute(const Schedule &plan, Span<const int> ids, Span<float> out,
               int pad, size_t start, KVLayout layout,
               const Row *batch = nullptr) {
    const size_t d = cfg.width, heads = cfg.heads, v = cfg.vocab;
    auto position_at = [&](size_t r) {
      return batch ? batch[r].position : start + r;
    };
    const auto rows = batch ? ids.size() : plan.rows, stride = rows * d;
    // Wide scratch is shared between QKV and the FFN. The residual survives
    // both.
    float *x = workspace.data(), *norm = x + stride, *delta = norm + stride,
          *ctx = delta + stride, *wide = ctx + stride;
    auto normalize = [&](Norm n) {
      add_norm(x, delta, n.gamma, n.beta, norm, rows, d);
    };
    for (auto step : plan.steps) {
      const auto i = step.layer;
      switch (step.op) {
      case Stage::Prompt:
      case Stage::Append:
        for (size_t r = 0; r < rows; r++) {
          int id = r < ids.size() ? ids[r] : pad;
          std::copy_n(token + id * d, d, x + r * d);
          std::copy_n(position + position_at(r) * d, d, delta + r * d);
        }
        normalize(layers.front().first);
        break;
      case Stage::QKV:
        layers[i].qkv.apply(norm, wide, rows, Act::None, batch != nullptr);
        break;
      case Stage::Attention: {
        float *k = cache.data() + i * 2 * slots * d, *values = k + slots * d;
        std::fill_n(ctx, stride, 0.f);
        for (size_t r = 0; r < ids.size(); r++) {
          const size_t pos = position_at(r);
          if (batch)
            layout = batch[r].layout;
          const size_t physical = layout.row(pos);
          auto q = wide + 3 * r * d;
          std::copy_n(q + d, d, k + physical * d);
          std::copy_n(q + 2 * d, d, values + physical * d);
          online_attention(q, k, values, ctx + r * d, pos + 1, d, heads,
                           plan.tiles, layout);
        }
        break;
      }
      case Stage::Project:
        layers[i].proj.apply(ctx, delta, rows, Act::None, batch != nullptr);
        break;
      case Stage::AddNorm:
        normalize(layers[i].second);
        break;
      case Stage::NextNorm:
        normalize(layers[i].first);
        break;
      case Stage::Expand:
        layers[i].up.apply(norm, wide, rows, Act::Gelu, batch != nullptr);
        break;
      case Stage::Contract:
        layers[i].down.apply(wide, delta, rows, Act::None, batch != nullptr);
        break;
      case Stage::FinalNorm:
        normalize(final);
        break;
      case Stage::Logits:
        gemm({batch ? norm : norm + (ids.size() - 1) * d, token, out.p,
              batch ? rows : 1, v, d, true},
             1);
        break;
      }
    }
  }
};
Decoder::Decoder(std::unique_ptr<State> s) : state(std::move(s)) {}
Decoder::~Decoder() = default;
Decoder::Decoder(Decoder &&) noexcept = default;
Result<Decoder> Decoder::create(Config c, Weights w,
                                std::vector<size_t> buckets) {
  using R = Result<Decoder>;
  try {
    return R::ok(
        Decoder(std::make_unique<State>(c, std::move(w), buckets, c.capacity)));
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "GPT allocation"});
  } catch (const std::exception &e) {
    return R::err({Code::BadFormat, e.what()});
  }
}
Status Decoder::prefill(Span<const int> ids, Span<float> out, int pad) {
  return state->run(false, ids, out, pad);
}
Status Decoder::decode(int id, Span<float> out) {
  return state->run(true, {&id, 1}, out, 0);
}
void Decoder::reset() { state->cursor = state->last_bucket = 0; }
Stats Decoder::stats() const {
  return {state->cursor,
          state->last_bucket,
          2 * state->prompts.size(),
          4 * state->cache.size(),
          4 * state->workspace.size(),
          state->projection_bytes};
}
size_t Decoder::capacity() const { return state->cfg.capacity; }
size_t Decoder::vocab() const { return state->cfg.vocab; }
} // namespace astra::gpt
namespace astra::gpt {
struct PagedDecoder::Impl {
  std::mutex lock;
  size_t span;
  PageDirectory pages;
  Decoder::State engine;
  std::vector<Decoder::State::Row> batch;
  Impl(Config c, Weights w, const std::vector<size_t> &buckets,
       size_t block_tokens, size_t blocks)
      : span(block_tokens), pages(span, blocks, c.capacity),
        engine(c, std::move(w), buckets, span * blocks), batch(c.capacity) {}
};
PagedDecoder::PagedDecoder(std::unique_ptr<Impl> p) : impl(std::move(p)) {}
PagedDecoder::~PagedDecoder() = default;
PagedDecoder::PagedDecoder(PagedDecoder &&) noexcept = default;
Result<PagedDecoder> PagedDecoder::create(Config c, Weights w,
                                          std::vector<size_t> buckets,
                                          size_t span, size_t blocks) {
  using R = Result<PagedDecoder>;
  try {
    if (!span || !blocks || span > c.capacity || blocks > SIZE_MAX / span)
      return R::err({Code::BadFormat, "invalid KV pool geometry"});
    return R::ok(PagedDecoder(
        std::make_unique<Impl>(c, std::move(w), buckets, span, blocks)));
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "paged GPT allocation"});
  } catch (const std::exception &e) {
    return R::err({Code::BadFormat, e.what()});
  }
}
Result<SequenceId> PagedDecoder::start(Span<const int> ids, Span<float> out,
                                       int pad) {
  std::lock_guard<std::mutex> guard(impl->lock);
  SequenceId id = 0;
  auto s =
      impl->engine.run(false, ids, out, pad, &impl->pages, &id, impl->span);
  if (!s.ok())
    return Result<SequenceId>::err(s);
  return Result<SequenceId>::ok(std::move(id));
}
Result<SequenceId> PagedDecoder::fork(SequenceId id) {
  std::lock_guard<std::mutex> guard(impl->lock);
  return impl->pages.fork(id);
}
size_t PagedDecoder::capacity() const { return impl->engine.cfg.capacity; }
Status PagedDecoder::append_batch(Span<const SequenceId> seqs,
                                  Span<const int> tokens, Span<float> logits) {
  std::lock_guard<std::mutex> guard(impl->lock);
  const size_t n = seqs.size();
  if (!n || n > capacity() || n != tokens.size() || n > SIZE_MAX / vocab() ||
      logits.size() != n * vocab())
    return {Code::ShapeMismatch, "invalid batch dimensions"};
  auto &pool = impl->pages;
  size_t needed = 0;
  // Preflight all requests so failed batches never advance a prefix.
  for (size_t r = 0; r < n; ++r) {
    const size_t len = pool.length(seqs[r]);
    if (!len || len == capacity() || tokens[r] < 0 ||
        size_t(tokens[r]) >= vocab() ||
        std::find(seqs.begin(), seqs.begin() + r, seqs[r]) != seqs.begin() + r)
      return {Code::BadFormat, "invalid batch entry"};
    needed += len % impl->span == 0;
    impl->batch[r].position = len;
  }
  if (needed > pool.stats().free_blocks)
    return {Code::OOM, "KV batch exhausted"};
  for (size_t r = 0; r < n; ++r) {
    auto status = pool.append(seqs[r]);
    ASTRA_ASSERT(status.ok());
    impl->batch[r].layout = {pool.table(seqs[r]), impl->span};
  }
  auto &engine = impl->engine;
  engine.compute(engine.appends.back(), tokens, logits, 0, 0, {},
                 impl->batch.data());
  return {};
}
Status PagedDecoder::append(SequenceId id, int token, Span<float> out) {
  std::lock_guard<std::mutex> guard(impl->lock);
  return impl->engine.run(true, {&token, 1}, out, 0, &impl->pages, &id,
                          impl->span);
}
Status PagedDecoder::release(SequenceId id) {
  std::lock_guard<std::mutex> guard(impl->lock);
  return impl->pages.release(id);
}
PagedStats PagedDecoder::stats() const {
  std::lock_guard<std::mutex> guard(impl->lock);
  return {impl->pages.stats(), impl->engine.cache.size() * sizeof(float),
          impl->engine.workspace.size() * sizeof(float),
          impl->engine.projection_bytes};
}
bool PagedDecoder::consistent() const {
  std::lock_guard<std::mutex> guard(impl->lock);
  return impl->pages.consistent();
}
size_t PagedDecoder::vocab() const { return impl->engine.cfg.vocab; }
} // namespace astra::gpt
