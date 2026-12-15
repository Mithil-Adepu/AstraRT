#include "astra/memory/waves.h"
namespace astra {
Waves plan_waves(const Graph &g, const Plan &p) {
  auto overlaps = [&](int a, int b) {
    if (a == b)
      return true;
    auto x = p.handle[a], y = p.handle[b];
    if (x.space || y.space)
      return false;
    return x.offset < y.offset + bytes(g.tensors[b].shape).value() &&
           y.offset < x.offset + bytes(g.tensors[a].shape).value();
  };
  auto hazard = [&](const Node &earlier, const Node &later) {
    int x = earlier.out.front(), y = later.out.front();
    if (overlaps(x, y))
      return true;
    for (int in : later.in)
      if (overlaps(x, in))
        return true;
    // WAR: the logical tensors can differ while their arena ranges intersect.
    for (int in : earlier.in)
      if (overlaps(in, y))
        return true;
    return false;
  };
  Waves waves;
  std::vector<size_t> depth(g.nodes.size());
  for (auto &node : g.nodes) {
    auto &level = depth[node.id];
    for (int j = 0; j < node.id; ++j)
      if (hazard(g.nodes[j], node))
        level = std::max(level, depth[j] + 1);
    if (waves.size() == level)
      waves.emplace_back();
    waves[level].push_back(node.id);
  }
  return waves;
}
} // namespace astra
