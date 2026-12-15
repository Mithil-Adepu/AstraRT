#include "astra/memory/planner.h"
#include <numeric>
#include <stdexcept>
namespace astra {
namespace {
struct Range {
  int id, start, end;
  size_t raw, size, offset = 0;
};
size_t plus(size_t a, size_t b) {
  if (b > SIZE_MAX - a)
    throw std::overflow_error("plan size");
  return a + b;
}
} // namespace
Result<Plan> plan_memory(const Graph &g, const PlanOpts &opts,
                         const ScratchReq &req) {
  using R = Result<Plan>;
  try {
    auto status = g.validate();
    if (!status.ok())
      return R::err(status);
    size_t align = opts.align;
    if (align != 64 || req.per_node.size() != g.nodes.size())
      return R::err({Code::BadFormat, "plan options"});
    Plan p{};
    size_t count = g.tensors.size();
    p.handle.resize(count);
    std::vector<int> base(count), uses(count);
    std::iota(base.begin(), base.end(), 0);
    std::vector<Range> life(count);
    for (auto &t : g.tensors) {
      p.handle[t.id] = {t.kind == Kind::Weight       ? 1
                        : t.kind == Kind::Activation ? 0
                                                     : 2,
                        t.kind == Kind::Weight ? t.w_off : 0};
    }
    for (auto &n : g.nodes)
      for (int id : n.in)
        ++uses[id];
    for (auto &n : g.nodes) {
      p.order.push_back(n.id);
      p.scratch_bytes = std::max(p.scratch_bytes, req.per_node[n.id]);
      for (int id : n.in)
        life[base[id]].end = n.id;
      int id = n.out[0], x = n.in[0];
      if (g.tensors[id].kind != Kind::Activation)
        continue;
      size_t raw = bytes(g.tensors[id].shape).value();
      if (view(n.op) ||
          ((n.op == Op::Relu || n.op == Op::Gelu) && opts.inplace &&
           base[x] == x && uses[x] == 1 && life[x].raw == raw)) {
        base[id] = base[x];
        continue;
      }
      life[id] = {id, n.id, n.id, raw, plus(raw, align - 1) & ~(align - 1)};
    }
    std::vector<Range> sorted, placed;
    for (auto r : life)
      if (r.raw)
        sorted.push_back(r);
    std::sort(sorted.begin(), sorted.end(), [](auto &a, auto &b) {
      return a.size != b.size ? a.size > b.size : a.start < b.start;
    });
    for (auto r : sorted) {
      size_t cursor = 0, gap = SIZE_MAX;
      for (auto &b : placed) {
        if (r.start > b.end || b.start > r.end)
          continue;
        if (b.offset >= cursor && b.offset - cursor >= r.size &&
            b.offset - cursor < gap) {
          gap = b.offset - cursor;
          r.offset = cursor;
        }
        cursor = std::max(cursor, b.offset + b.size);
      }
      if (gap == SIZE_MAX)
        r.offset = cursor;
      p.handle[r.id].offset = r.offset;
      p.activation_bytes = std::max(p.activation_bytes, plus(r.offset, r.size));
      placed.insert(
          std::lower_bound(placed.begin(), placed.end(), r.offset,
                           [](auto &a, size_t off) { return a.offset < off; }),
          r);
    }
    for (size_t i = 0; i < count; i++)
      p.handle[i] = p.handle[base[i]];
    for (auto &n : g.nodes) {
      size_t raw = 0, aligned = 0;
      for (auto &r : placed)
        if (r.start <= n.id && n.id <= r.end) {
          raw = plus(raw, r.raw);
          aligned = plus(aligned, r.size);
        }
      p.lb_raw = std::max(p.lb_raw, raw);
      p.lb_aligned = std::max(p.lb_aligned, aligned);
    }
    p.scratch_offset = p.activation_bytes;
    p.arena_bytes = plus(p.activation_bytes, p.scratch_bytes);
    auto checked = check_plan(g, p, req);
    if (!checked.ok())
      return R::err(checked);
    return R::ok(std::move(p));
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "plan"});
  } catch (const std::exception &e) {
    return R::err({Code::BadFormat, e.what()});
  }
}
} // namespace astra
