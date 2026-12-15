#include "astra/runtime/executor.h"
#include "astra/core/index.h"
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
    if (!cpu || opts.threads < 1 || !opts.inter_op ||
        (opts.inter_op > 1 &&
         opts.inter_op > cpu_budget() / size_t(opts.threads)))
      return R::err({Code::BadFormat, "invalid execution settings"});
    ScratchReq req;
    for (auto &node : g.nodes) {
      size_t size = cpu->scratch_bytes(node);
      if (node.op == Op::MatMul) {
        size_t total = 0;
        for (int id : node.in) {
          auto shape = g.tensors[id].shape;
          size_t panel = bytes({shape[shape.size() - 2], shape.back()}).value();
          if (panel > SIZE_MAX - total)
            return R::err({Code::BadFormat, "scratch overflow"});
          total += panel;
        }
        size = std::max(size, total);
      }
      req.per_node.push_back(size);
    }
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
      if (opts.stage_io) {
        bool io = t.kind == Kind::Input || t.kind == Kind::Output;
        auto buf = block(io ? bytes(t.shape).value() : 0);
        if (io && !buf)
          return R::err({Code::OOM, "staging"});
        e.stage_.push_back(std::move(buf));
      }
      const void *ptr = nullptr;
      if (t.kind == Kind::Weight)
        ptr = w.get(t.id);
      if (!p.handle[t.id].space)
        ptr = static_cast<char *>(e.arena_.get()) + p.handle[t.id].offset;
      e.slots_.push_back({t.id, ptr, t.shape, contiguous(t.shape)});
    }
    for (auto &n : g.nodes) {
      if (opts.profile) {
        Event ev{n.op, n.id};
        if (!view(n.op)) {
          for (int id : n.in)
            ev.counters.bytes_in += bytes(g.tensors[id].shape).value();
          ev.counters.bytes_out = bytes(g.tensors[n.out[0]].shape).value();
        }
        e.events.push_back(ev);
      }
      if (opts.capture)
        e.snapshots.emplace_back(numel(g.tensors[n.out[0]].shape).value());
    }
    if (opts.inter_op > 1) {
      e.waves_ = plan_waves(g, p);
      e.completions_.reserve(opts.inter_op);
      for (size_t i = 0; i < opts.inter_op; ++i)
        e.queues_.push_back(
            std::make_unique<CommandQueue>(opts.threads, p.scratch_bytes));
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
Status Executor::execute_node(int id, ExecCtx &ctx) {
  auto &node = g_.nodes[id];
  auto &slot = slots_[node.out[0]];
  {
    Event *event = opts_.profile ? &events[node.id] : nullptr;
    Scope timer(event);
    ctx.pack_ns = 0;
    if (view(node.op)) {
      auto &parent = slots_[node.in[0]];
      slot.data = parent.data;
      if (node.op == Op::Transpose) {
        auto &perm = std::get<std::vector<int64_t>>(node.attrs.at("perm"));
        for (size_t i = 0; i < perm.size(); ++i)
          slot.strides[i] = parent.strides[perm[i]];
      }
    } else {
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
      auto s = cpu_->execute(node, {args, node.in.size()}, {&dst, 1}, ctx);
      if (!s.ok())
        return s;
    }
    if (event)
      event->pack_ns = ctx.pack_ns;
  }
  if (opts_.capture) {
    auto &snap = snapshots[node.id];
    for (size_t i = 0; i < snap.size(); i++)
      snap[i] = slot.as<float>()[offset(i, slot.shape, slot.strides)];
  }
  return {};
}
Status Executor::dispatch() {
  ExecCtx ctx{opts_.threads,
              p_.scratch_bytes
                  ? static_cast<char *>(arena_.get()) + p_.scratch_offset
                  : nullptr,
              p_.scratch_bytes};

  // Caller-owned buffers can alias even when graph IDs differ. Preserve
  // synchronous ordering in that case instead of racing on external data.
  bool parallel = !queues_.empty();
  if (parallel) {
    auto overlap = [&](int a, int b) {
      auto x = reinterpret_cast<uintptr_t>(slots_[a].data);
      auto y = reinterpret_cast<uintptr_t>(slots_[b].data);
      return x <= y ? y - x < bytes(slots_[a].shape).value()
                    : x - y < bytes(slots_[b].shape).value();
    };
    for (int out : g_.outputs) {
      for (int in : g_.inputs)
        if (overlap(out, in))
          parallel = false;
      for (int other : g_.outputs)
        if (out != other && overlap(out, other))
          parallel = false;
    }
  }
  if (!parallel) {
    for (auto &node : g_.nodes) {
      auto status = execute_node(node.id, ctx);
      if (!status.ok())
        return status;
    }
    return {};
  }
  auto call = [](void *self, int id, ExecCtx &context) {
    return static_cast<Executor *>(self)->execute_node(id, context);
  };
  for (auto &wave : waves_) {
    if (wave.size() == 1) {
      auto s = execute_node(wave.front(), ctx);
      if (!s.ok())
        return s;
      continue;
    }
    for (size_t base = 0; base < wave.size(); base += queues_.size()) {
      completions_.clear();
      for (size_t j = 0; j < queues_.size() && base + j < wave.size(); ++j)
        completions_.push_back(queues_[j]->submit(call, this, wave[base + j]));
      // Even on error, join every peer before releasing borrowed buffers.
      Status first;
      for (auto &done : completions_) {
        auto s = done.wait();
        if (first.ok() && !s.ok())
          first = std::move(s);
      }
      if (!first.ok())
        return first;
    }
  }
  return {};
}
Status Executor::run(Span<const TensorView> inputs,
                     Span<MutTensorView> outputs) {
  if (inputs.size() != g_.inputs.size() || outputs.size() != g_.outputs.size())
    return {Code::ShapeMismatch, "external arity"};
  io_copy_bytes = 0;
  auto valid = [&](const auto &v, int id) {
    if (!v.data || v.dt != DType::F32 || v.shape != slots_[id].shape ||
        v.strides.size() != v.shape.size())
      return false;
    if (is_contiguous(v.shape, v.strides))
      return true;
    if (!opts_.stage_io)
      return false;
    size_t limit = PTRDIFF_MAX / sizeof(float);
    for (size_t i = 0; i < v.shape.size(); ++i) {
      if (v.strides[i] < 1 || size_t(v.shape[i] - 1) > limit / v.strides[i])
        return false;
      limit -= (v.shape[i] - 1) * v.strides[i];
    }
    return true;
  };
  for (size_t i = 0; i < inputs.size(); ++i)
    if (!valid(inputs[i], g_.inputs[i]))
      return {Code::UnsupportedOp, "input shape or strides"};
  for (size_t i = 0; i < outputs.size(); ++i)
    if (!valid(outputs[i], g_.outputs[i]))
      return {Code::UnsupportedOp, "output shape or strides"};
  for (size_t i = 0; i < inputs.size(); ++i) {
    int id = g_.inputs[i];
    auto &v = inputs[i];
    slots_[id].data = v.data;
    if (!is_contiguous(v.shape, v.strides)) {
      auto dst = static_cast<float *>(stage_[id].get());
      for (size_t j = 0; j < numel(v.shape).value(); j++)
        dst[j] = v.as<float>()[offset(j, v.shape, v.strides)];
      slots_[id].data = dst;
      io_copy_bytes += bytes(v.shape).value();
    }
  }
  for (size_t i = 0; i < outputs.size(); ++i)
    slots_[g_.outputs[i]].data =
        is_contiguous(outputs[i].shape, outputs[i].strides)
            ? outputs[i].data
            : stage_[g_.outputs[i]].get();
  auto s = dispatch();
  if (s.ok())
    for (size_t i = 0; i < outputs.size(); i++) {
      auto &v = outputs[i];
      if (is_contiguous(v.shape, v.strides))
        continue;
      auto src = slots_[g_.outputs[i]].as<float>();
      for (size_t j = 0; j < numel(v.shape).value(); j++)
        v.as<float>()[offset(j, v.shape, v.strides)] = src[j];
      io_copy_bytes += bytes(v.shape).value();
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
