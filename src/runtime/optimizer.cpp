#include "astra/graph/optimizer.h"
#include "astra/ops/ops.h"
namespace astra {
// Keep original ids until all consumers have been rewritten.
Status optimize(Graph &g, WeightStore &w, bool fuse) {
  auto s = infer_shapes(g);
  if (!s.ok())
    return s;
  std::vector<int> uses(g.tensors.size()), producer(g.tensors.size(), -1);
  std::vector<bool> live(g.tensors.size());
  for (auto &n : g.nodes)
    for (int x : n.in)
      uses[x]++;
  for (int x : g.outputs)
    live[x] = true;
  std::vector<Node> nodes;
  for (auto &n : g.nodes) {
    int x = n.in[0], y = n.out[0];
    if ((n.op == Op::Relu || n.op == Op::Add) &&
        g.tensors[y].kind == Kind::Activation &&
        std::all_of(n.in.begin(), n.in.end(), [&](int id) {
          return g.tensors[id].kind == Kind::Weight;
        })) {
      auto b = block(bytes(g.tensors[y].shape).value());
      if (!b)
        return {Code::OOM, "fold constant"};
      auto dst = static_cast<float *>(b.get());
      auto src = static_cast<const float *>(w.get(x));
      auto count = numel(g.tensors[y].shape).value();
      if (n.op == Op::Relu)
        relu(src, dst, count);
      else
        add(src, static_cast<const float *>(w.get(n.in[1])), dst, count,
            numel(g.tensors[n.in[1]].shape).value());
      w.own_constant(y, std::move(b));
      g.tensors[y].kind = Kind::Weight;
      continue;
    }
    if (fuse && uses[x] == 1 && producer[x] >= 0 &&
        g.tensors[x].kind == Kind::Activation) {
      auto &prev = nodes[producer[x]];
      if (prev.op == Op::Gemm && prev.epi.act == Act::None) {
        bool merged = false;
        if (n.op == Op::Add && prev.epi.bias_id < 0) {
          int b = n.in[1];
          if (g.tensors[b].kind == Kind::Weight &&
              g.tensors[b].shape.size() == 1) {
            prev.in.push_back(b);
            prev.epi.bias_id = b;
            merged = true;
          }
        }
        if (n.op == Op::Relu || n.op == Op::Gelu) {
          prev.epi.act = n.op == Op::Relu ? Act::Relu : Act::Gelu;
          if (n.op == Op::Gelu)
            prev.epi.approx = std::get<int64_t>(n.attrs.at("approx"));
          merged = true;
        }
        if (merged) {
          prev.out[0] = y;
          producer[y] = producer[x];
          continue;
        }
      }
    }
    producer[y] = nodes.size();
    nodes.push_back(n);
  }
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it)
    if (live[it->out[0]])
      for (int x : it->in)
        live[x] = true;
  for (int x : g.inputs)
    live[x] = true;
  Graph out{};
  out.version = g.version;
  std::vector<int> map(live.size(), -1), old;
  for (auto t : g.tensors)
    if (live[t.id]) {
      old.push_back(t.id);
      map[t.id] = out.tensors.size();
      t.id = out.tensors.size();
      out.tensors.push_back(t);
    }
  for (auto n : nodes)
    if (live[n.out[0]]) {
      n.id = out.nodes.size();
      for (int &x : n.in)
        x = map[x];
      n.out[0] = map[n.out[0]];
      if (n.epi.bias_id >= 0)
        n.epi.bias_id = n.in[2];
      out.nodes.push_back(n);
    }
  for (int x : g.inputs)
    out.inputs.push_back(map[x]);
  for (int x : g.outputs)
    out.outputs.push_back(map[x]);
  s = infer_shapes(out);
  if (!s.ok())
    return s;
  w.remap(old);
  g = std::move(out);
  return {};
}
} // namespace astra
