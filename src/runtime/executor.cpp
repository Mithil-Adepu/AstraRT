#include "astra/runtime/executor.h"
#include "astra/ops/gemm.h"
#include <chrono>
namespace astra {
Result<Executor> Executor::create(Graph &&g, WeightStore &&w, Plan &&p,
                                  std::unique_ptr<IBackend> cpu,
                                  ExecOpts opts) {
  using R = Result<Executor>;
  try {
    auto status = infer_shapes(g);
    if (!status.ok())
      return R::err(status);
    if (!cpu || opts.threads < 1)
      return R::err({Code::BadFormat, "invalid execution settings"});
    ScratchReq req;
    for (auto &node : g.nodes)
      req.per_node.push_back(cpu->scratch_bytes(node));
    if (p.handle.empty()) {
      auto result = plan_memory(g, {}, req);
      if (!result.ok())
        return R::err(result.status());
      p = result.take();
    }
    auto check = check_plan(g, p, req);
    if (!check.ok())
      return R::err(check);
    Executor e;
    if (opts.prepack) {
      Gemm dummy{nullptr, nullptr, nullptr, 0, 0, 0};
      auto start = std::chrono::steady_clock::now();
      auto pack = w.prepack(g, {int(dummy.tile.nc), int(dummy.tile.kc)});
      if (!pack.ok())
        return R::err(pack);
      e.pack_us = std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - start)
                      .count();
    }
    e.arena_ = block(p.arena_bytes);
    if (p.arena_bytes && !e.arena_)
      return R::err({Code::OOM, "arena"});
    for (auto &t : g.tensors) {
      const void *ptr = nullptr;
      if (t.kind == Kind::Weight)
        ptr = w.get(t.id);
      if (!p.handle[t.id].space)
        ptr = static_cast<char *>(e.arena_.get()) + p.handle[t.id].offset;
      e.slots_.push_back({t.id, ptr, t.shape, contiguous(t.shape)});
    }
    e.g_ = std::move(g);
    e.w_ = std::move(w);
    e.p_ = std::move(p);
    e.cpu_ = std::move(cpu);
    e.opts_ = opts;
    return R::ok(std::move(e));
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "executor"});
  } catch (const std::exception &e) {
    return R::err({Code::BadFormat, e.what()});
  }
}
Status Executor::run(Span<const TensorView> inputs,
                     Span<MutTensorView> outputs) {
  if (inputs.size() != g_.inputs.size() || outputs.size() != g_.outputs.size())
    return {Code::ShapeMismatch, "external arity"};
  auto valid = [&](const auto &v, int id) {
    return v.data && v.dt == DType::F32 && v.shape == slots_[id].shape &&
           is_contiguous(v.shape, v.strides);
  };
  for (size_t i = 0; i < inputs.size(); ++i)
    if (!valid(inputs[i], g_.inputs[i]))
      return {Code::UnsupportedOp, "input shape or strides"};
  for (size_t i = 0; i < outputs.size(); ++i)
    if (!valid(outputs[i], g_.outputs[i]))
      return {Code::UnsupportedOp, "output shape or strides"};
  for (size_t i = 0; i < inputs.size(); ++i)
    slots_[g_.inputs[i]].data = inputs[i].data;
  for (size_t i = 0; i < outputs.size(); ++i)
    slots_[g_.outputs[i]].data = outputs[i].data;
  ExecCtx ctx{opts_.threads,
              p_.scratch_bytes
                  ? static_cast<char *>(arena_.get()) + p_.scratch_offset
                  : nullptr,
              p_.scratch_bytes};
  Status s;
  for (auto &node : g_.nodes) {
    auto &slot = slots_[node.out[0]];
    if (view(node.op)) {
      slot.data = slots_[node.in[0]].data;
      continue;
    }
    TensorView args[3];
    for (size_t i = 0; i < node.in.size(); i++)
      args[i] = slots_[node.in[i]];
    MutTensorView dst{slot.id, const_cast<void *>(slot.data), slot.shape,
                      slot.strides};
    ctx.packed = nullptr;
    if (node.op == Op::Gemm) {
      auto b = w_.get_packed(node.in[1]);
      if (b && b->trans == std::get<bool>(node.attrs.at("transB")) &&
          b->NR == (avx2() ? 128 : 96))
        ctx.packed = b->data;
    }
    s = cpu_->execute(node, {args, node.in.size()}, {&dst, 1}, ctx);
    if (!s.ok())
      break;
  }
  for (int id : g_.inputs)
    slots_[id].data = nullptr;
  for (int id : g_.outputs)
    slots_[id].data = nullptr;
  for (auto &node : g_.nodes)
    if (view(node.op))
      slots_[node.out[0]].data = nullptr;
  return s;
}
} // namespace astra
