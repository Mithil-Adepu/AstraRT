#include "astra/backend/cpu_backend.h"
#include "astra/ops/ops.h"
namespace astra {
Status CpuBackend::execute(const Node &node, Span<const TensorView> in,
                           Span<MutTensorView> out, ExecCtx &ctx) {
  auto a = in[0].as<float>();
  auto c = out[0].as<float>();
  auto n = numel(out[0].shape).value();
  switch (node.op) {
  case Op::Gemm: {
    Gemm g{a,
           in[1].as<float>(),
           c,
           size_t(in[0].shape[0]),
           size_t(out[0].shape[1]),
           size_t(in[0].shape[1]),
           std::get<bool>(node.attrs.at("transB")),
           float(std::get<double>(node.attrs.at("alpha")))};
    g.packed = ctx.packed;
    g.bias = in.size() == 3 ? in[2].as<float>() : nullptr;
    g.act = node.epi.act;
    g.approx = node.epi.approx;
    g.threads = ctx.threads;
    if (ctx.threads > 1) {
      gemm(g, 6);
      break;
    }
    gemm(g, avx2() && std::min({g.m, g.n, g.k}) >= 8 ? 5 : 2);
    break;
  }
  case Op::Add:
    add(a, in[1].as<float>(), c, n, numel(in[1].shape).value());
    break;
  case Op::Gelu: {
    int approx = std::get<int64_t>(node.attrs.at("approx"));
    for (size_t i = 0; i < n; ++i)
      c[i] = gelu(a[i], approx);
    break;
  }
  case Op::Softmax:
  case Op::LayerNorm: {
    size_t width = in[0].shape.back();
    for (size_t r = 0; r < n; r += width) {
      if (node.op == Op::Softmax)
        softmax(a + r, c + r, width);
      else
        layernorm(a + r, in[1].as<float>(), in[2].as<float>(), c + r, width,
                  std::get<double>(node.attrs.at("eps")));
    }
    break;
  }
  case Op::Relu:
    relu(a, c, n);
    break;
  case Op::Contiguous:
    std::copy_n(a, n, c);
    break;
  default:
    return {Code::UnsupportedOp, "unknown CPU op"};
  }
  return {};
}
} // namespace astra
