#include "astra/memory/planner.h"
#include <numeric>
#include <set>
namespace astra {
Status check_plan(const Graph &g, const Plan &p, const ScratchReq &r) {
  Status bad{Code::BadFormat, "invalid plan or overlapping live buffers"};
  if (!g.validate().ok() || p.handle.size() != g.tensors.size() ||
      p.order.size() != g.nodes.size() || r.per_node.size() != g.nodes.size() ||
      p.activation_bytes % 64 || p.activation_bytes < p.lb_aligned ||
      p.lb_aligned < p.lb_raw || p.scratch_offset != p.activation_bytes ||
      p.arena_bytes < p.activation_bytes ||
      p.scratch_bytes != p.arena_bytes - p.activation_bytes)
    return bad;
  std::vector<int> roots(g.tensors.size()), uses(roots.size());
  std::iota(roots.begin(), roots.end(), 0);
  for (auto &n : g.nodes) {
    if (p.order[n.id] != n.id || r.per_node[n.id] > p.scratch_bytes)
      return bad;
    for (int id : n.in)
      ++uses[id];
    if (view(n.op))
      roots[n.out[0]] = roots[n.in[0]];
  }
  for (auto &t : g.tensors) {
    auto h = p.handle[t.id], root = p.handle[roots[t.id]];
    if (h.space != root.space || h.offset != root.offset)
      return bad;
    auto &owner = g.tensors[roots[t.id]];
    if (bytes(t.shape).value() != bytes(owner.shape).value())
      return bad;
    if (owner.kind == Kind::Activation) {
      if (h.space || h.offset % 64 || h.offset >= p.activation_bytes ||
          bytes(t.shape).value() > p.activation_bytes - h.offset)
        return bad;
    } else if (owner.kind == Kind::Weight) {
      if (h.space != 1 || h.offset != owner.w_off)
        return bad;
    } else if (h.space != 2 || h.offset)
      return bad;
  }
  // Walk backwards. At a producer only its output is new relative to the
  // live-before set, so each conflicting pair is checked at its later birth.
  std::set<int> live;
  for (auto it = g.nodes.rbegin(); it != g.nodes.rend(); ++it) {
    auto &n = *it;
    int y = n.out[0];
    if (!view(n.op))
      live.erase(y);
    for (int x : n.in)
      live.insert(roots[x]);
    if (view(n.op) || p.handle[y].space)
      continue;
    auto start = p.handle[y].offset, len = bytes(g.tensors[y].shape).value();
    for (int x : live) {
      if (p.handle[x].space)
        continue;
      auto off = p.handle[x].offset, size = bytes(g.tensors[x].shape).value();
      if (start >= off + size || off >= start + len)
        continue;
      if ((n.op == Op::Relu || n.op == Op::Gelu) && x == n.in[0] &&
          uses[x] == 1 && off == start && len == size)
        continue;
      return bad;
    }
  }
  return {};
}
} // namespace astra
