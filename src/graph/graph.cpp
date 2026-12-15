#include "astra/graph/graph.h"
#include <cmath>
namespace astra {
static Status validate_ops(const Graph &);
Status Graph::validate() const {
  if (version != 1)
    return {Code::BadVersion, "graph version"};
  Status bad{Code::BadFormat, "invalid SSA, id or attributes"};
  std::vector<bool> ready(tensors.size()), listed(tensors.size());
  auto valid = [&](int id) { return id >= 0 && size_t(id) < tensors.size(); };
  if (inputs.empty() || outputs.empty())
    return bad;
  for (auto list : {&inputs, &outputs})
    for (int id : *list) {
      if (!valid(id) || listed[id] ||
          tensors[id].kind != (list == &inputs ? Kind::Input : Kind::Output))
        return bad;
      listed[id] = true;
    }
  for (size_t i = 0; i < tensors.size(); i++) {
    auto &t = tensors[i];
    if (t.id != int(i) || !bytes(t.shape).ok() || t.dt != DType::F32)
      return bad;
    if ((t.kind == Kind::Input || t.kind == Kind::Output) != listed[i])
      return bad;
    ready[i] = t.kind == Kind::Weight || t.kind == Kind::Input;
  }
  for (size_t i = 0; i < nodes.size(); i++) {
    auto &n = nodes[i];
    if (n.id != int(i) || n.out.size() != 1 || !valid(n.out[0]) ||
        ready[n.out[0]] || n.in.empty() || n.in.size() > 3)
      return bad;
    for (int id : n.in)
      if (!valid(id) || !ready[id])
        return bad;
    if (n.op != Op::Gemm && (n.epi.act != Act::None || n.epi.bias_id != -1))
      return bad;
    if (n.epi.approx != 0 && n.epi.approx != 1)
      return bad;
    if (view(n.op) && tensors[n.out[0]].kind == Kind::Output)
      return bad;
    ready[n.out[0]] = true;
  }
  if (std::find(ready.begin(), ready.end(), false) != ready.end())
    return bad;
  return validate_ops(*this);
}
Status infer_shapes(Graph &g) { return g.validate(); }
static Status validate_ops(const Graph &g) {
  Status bad{Code::BadFormat, "wrong attribute type or arity"};
  Status mismatch{Code::ShapeMismatch, "inconsistent tensor shapes"};
  Status unsupported{Code::UnsupportedOp, "unsupported layout or operator"};
  std::vector<Strides> strides;
  for (auto &t : g.tensors)
    strides.push_back(contiguous(t.shape));
  for (auto &n : g.nodes) {
    auto &a = n.attrs;
    auto input = [&](size_t i) -> const TensorInfo & {
      return g.tensors[n.in[i]];
    };
    Shape x = input(0).shape, y = x;
    int out = n.out[0];
    auto rank = x.size();
    if (!view(n.op) && n.op != Op::Contiguous && n.op != Op::MatMul)
      for (int id : n.in)
        if (!is_contiguous(g.tensors[id].shape, strides[id]))
          return unsupported;
    try {
      switch (n.op) {
      case Op::Gemm: {
        if (n.in.size() != (n.epi.bias_id < 0 ? 2u : 3u) || a.size() != 3 ||
            std::get<double>(a.at("beta")) != 0 ||
            !std::isfinite(float(std::get<double>(a.at("alpha")))))
          return bad;
        bool trans = std::get<bool>(a.at("transB"));
        auto b = input(1).shape;
        if (rank != 2 || b.size() != 2 || input(1).kind != Kind::Weight ||
            x[1] != b[trans ? 1 : 0])
          return mismatch;
        y[1] = b[trans ? 0 : 1];
        if (n.in.size() == 3 &&
            (n.in[2] != n.epi.bias_id || input(2).kind != Kind::Weight ||
             input(2).shape != Shape{y[1]}))
          return bad;
        break;
      }
      case Op::Add: {
        if (n.in.size() != 2 || !a.empty())
          return bad;
        auto b = input(1).shape;
        if (b.size() > rank ||
            !std::equal(b.begin(), b.end(), x.end() - b.size()))
          return unsupported;
        break;
      }
      case Op::Gelu: {
        if (n.in.size() != 1 || a.size() != 1)
          return bad;
        auto approx = std::get<int64_t>(a.at("approx"));
        if (approx != 0 && approx != 1)
          return bad;
        break;
      }
      case Op::LayerNorm:
      case Op::Softmax: {
        bool ln = n.op == Op::LayerNorm;
        if (n.in.size() != (ln ? 3u : 1u) || a.size() != (ln ? 2u : 1u))
          return bad;
        auto axis = std::get<int64_t>(a.at("axis"));
        if (axis != -1 && axis != int64_t(rank) - 1)
          return unsupported;
        if (ln) {
          double eps = std::get<double>(a.at("eps"));
          if (!(eps > 0 && std::isfinite(eps)))
            return bad;
          if (input(1).shape != Shape{x.back()} ||
              input(2).shape != Shape{x.back()})
            return mismatch;
        }
        break;
      }
      case Op::Relu:
      case Op::Contiguous:
        if (n.in.size() != 1 || !a.empty())
          return bad;
        break;
      case Op::Transpose: {
        if (n.in.size() != 1 || a.size() != 1)
          return bad;
        auto &perm = std::get<std::vector<int64_t>>(a.at("perm"));
        if (perm.size() != rank || g.tensors[out].shape.size() != rank)
          return bad;
        bool seen[4] = {};
        for (size_t i = 0; i < rank; i++) {
          auto j = perm[i];
          if (j < 0 || size_t(j) >= rank || seen[j])
            return bad;
          seen[j] = true;
          y[i] = x[j];
          strides[out][i] = strides[n.in[0]][j];
        }
        break;
      }
      case Op::MatMul: {
        if (n.in.size() != 2 || rank < 2 || a.size() != 3 ||
            std::get<bool>(a.at("transA")) ||
            !std::isfinite(float(std::get<double>(a.at("alpha")))))
          return bad;
        auto b = input(1).shape;
        bool tr = std::get<bool>(a.at("transB"));
        if (b.size() != rank ||
            !std::equal(x.begin(), x.end() - 2, b.begin()) ||
            x.back() != b[rank - (tr ? 1 : 2)])
          return mismatch;
        y[rank - 1] = b[rank - (tr ? 2 : 1)];
        break;
      }
      case Op::Reshape: {
        if (n.in.size() != 1 || a.size() != 1 ||
            !is_contiguous(x, strides[n.in[0]]))
          return unsupported;
        auto &dims = std::get<std::vector<int64_t>>(a.at("shape"));
        if (dims.size() > 4)
          return bad;
        y = {};
        for (auto d : dims)
          y.push_back(d);
        if (!bytes(y).ok() || bytes(x).value() != bytes(y).value())
          return mismatch;
        break;
      }
      default:
        return unsupported;
      }
    } catch (const std::exception &) {
      return bad;
    }
    if (y != g.tensors[out].shape)
      return mismatch;
  }
  return {};
}
} // namespace astra
