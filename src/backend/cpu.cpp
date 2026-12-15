#include "astra/backend/cpu_backend.h"
#include "astra/core/index.h"
#include "astra/ops/ops.h"
#include <chrono>
namespace astra {
Status CpuBackend::execute(const Node &node, Span<const TensorView> in,
                           Span<MutTensorView> out, ExecCtx &ctx) {
  auto a = in[0].as<float>();
  auto c = out[0].as<float>();
  auto n = numel(out[0].shape).value();
  switch (node.op) {
  case Op::MatMul: {
    auto &shape = in[0].shape;
    size_t rank = shape.size(), rows = shape[rank - 2], k = shape.back(),
           cols = out[0].shape.back();
    size_t batch = n / (rows * cols);
    bool tr = std::get<bool>(node.attrs.at("transB"));
    float scale = std::get<double>(node.attrs.at("alpha"));
    float *left = static_cast<float *>(ctx.scratch);
    float *right = left + rows * k;
    for (size_t b = 0; b < batch; ++b) {
      auto start = std::chrono::steady_clock::now();
      for (int arg = 0; arg < 2; arg++) {
        auto &v = in[arg];
        size_t count = arg ? k * cols : rows * k;
        auto ptr = v.as<float>() + offset(b * count, v.shape, v.strides);
        auto dst = arg ? right : left;
        size_t width = v.shape.back();
        for (size_t i = 0; i < count / width; i++)
          for (size_t j = 0; j < width; j++)
            dst[i * width + j] =
                ptr[i * v.strides[rank - 2] + j * v.strides[rank - 1]];
      }
      ctx.pack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      gemm({left, right, c + b * rows * cols, rows, cols, k, tr, scale},
           avx2() && std::min({rows, cols, k}) >= 8 ? 5 : 2);
    }
    break;
  }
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
    for (size_t i = 0; i < n; i++)
      c[i] = a[offset(i, in[0].shape, in[0].strides)];
    break;
  default:
    return {Code::UnsupportedOp, "unknown CPU op"};
  }
  return {};
}
} // namespace astra
