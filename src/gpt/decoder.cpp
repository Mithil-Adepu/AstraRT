#include "astra/gpt/decoder.h"
#include "astra/ops/decode.h"
#include "astra/ops/ops.h"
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
  Ptr qkv, proj, up, down;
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
void linear(Ptr x, Ptr w, float *y, size_t rows, size_t k, size_t n,
            Act act = Act::None) {
  Gemm job{x, w, y, rows, n, k};
  job.act = act;
  gemm(job, avx2() && std::min({rows, k, n}) >= 8 ? 5 : 2);
}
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
  size_t cursor = 0, last_bucket = 0;
  State(Config c, Weights &&w, const std::vector<size_t> &buckets)
      : cfg(c), weights(std::move(w)) {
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
    token = param("token.weight", {v, d});
    position = param("position.weight", {t, d});
    final = norm("final");
    for (size_t i = 0; i < c.layers; i++) {
      auto prefix = "blocks." + std::to_string(i) + ".";
      layers.push_back({norm(prefix + "ln1"), norm(prefix + "ln2"),
                        param(prefix + "qkv.weight", {d, 3 * d}),
                        param(prefix + "proj.weight", {d, d}),
                        param(prefix + "up.weight", {d, 4 * d}),
                        param(prefix + "down.weight", {4 * d, d})});
    }
    cache.resize(count({l, 2, t, d}));
    workspace.resize(count({8, t, d}));
    for (auto n : buckets) {
      prompts.emplace_back(n, c.layers, false);
      appends.emplace_back(n, c.layers, true);
    }
  }
  Status run(bool append, Span<const int> ids, Span<float> out, int pad) {
    const size_t cap = cfg.capacity, d = cfg.width, heads = cfg.heads,
                 v = cfg.vocab;
    const size_t start = append ? cursor : 0;
    if (!ids.size() || ids.size() > cap - start || (append && !cursor) ||
        out.size() != v)
      return {Code::ShapeMismatch, "invalid sequence length, state or output"};
    auto valid = [&](int id) { return id >= 0 && size_t(id) < v; };
    if (!valid(pad) || !std::all_of(ids.begin(), ids.end(), valid))
      return {Code::BadFormat, "token outside vocabulary"};
    auto &plans = append ? appends : prompts;
    const auto &plan = *std::lower_bound(
        plans.begin(), plans.end(), start + ids.size(),
        [](const Schedule &p, size_t n) { return p.limit < n; });
    const auto rows = plan.rows, stride = rows * d;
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
          std::copy_n(position + (start + r) * d, d, delta + r * d);
        }
        normalize(layers.front().first);
        break;
      case Stage::QKV:
        linear(norm, layers[i].qkv, wide, rows, d, 3 * d);
        break;
      case Stage::Attention: {
        float *k = cache.data() + i * 2 * cap * d, *values = k + cap * d;
        std::fill_n(ctx, stride, 0.f);
        for (size_t r = 0; r < ids.size(); r++) {
          const size_t pos = start + r;
          auto q = wide + 3 * r * d;
          std::copy_n(q + d, d, k + pos * d);
          std::copy_n(q + 2 * d, d, values + pos * d);
          online_attention(q, k, values, ctx + r * d, pos + 1, d, heads,
                           plan.tiles);
        }
        break;
      }
      case Stage::Project:
        linear(ctx, layers[i].proj, delta, rows, d, d);
        break;
      case Stage::AddNorm:
        normalize(layers[i].second);
        break;
      case Stage::NextNorm:
        normalize(layers[i].first);
        break;
      case Stage::Expand:
        linear(norm, layers[i].up, wide, rows, d, 4 * d, Act::Gelu);
        break;
      case Stage::Contract:
        linear(wide, layers[i].down, delta, rows, 4 * d, d);
        break;
      case Stage::FinalNorm:
        normalize(final);
        break;
      case Stage::Logits:
        gemm({norm + (ids.size() - 1) * d, token, out.p, 1, v, d, true}, 1);
        break;
      }
    }
    cursor = start + ids.size();
    last_bucket = plan.limit;
    return {};
  }
};
Decoder::Decoder(std::unique_ptr<State> s) : state(std::move(s)) {}
Decoder::~Decoder() = default;
Decoder::Decoder(Decoder &&) noexcept = default;
Result<Decoder> Decoder::create(Config c, Weights w,
                                std::vector<size_t> buckets) {
  using R = Result<Decoder>;
  auto [cap, d, h, l, v] = c;
  if (!cap || !d || !h || !l || !v || d % h ||
      std::max({cap, d, l, v}) > INT32_MAX || buckets.empty() ||
      !buckets.front() || buckets.back() != cap ||
      !std::is_sorted(buckets.begin(), buckets.end()) ||
      std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end())
    return R::err({Code::BadFormat, "invalid GPT dimensions or buckets"});
  try {
    return R::ok(Decoder(std::make_unique<State>(c, std::move(w), buckets)));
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
  return {state->cursor, state->last_bucket, 2 * state->prompts.size(),
          4 * state->cache.size(), 4 * state->workspace.size()};
}
size_t Decoder::capacity() const { return state->cfg.capacity; }
size_t Decoder::vocab() const { return state->cfg.vocab; }
} // namespace astra::gpt
