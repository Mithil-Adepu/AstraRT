#include "astra/emulation/chain.h"
#include "astra/ops/gemm.h"
#include <chrono>
#include <stdexcept>
namespace astra::emulation {
namespace {
using Clock = std::chrono::steady_clock;
double ns(Clock::time_point t) {
  return std::chrono::duration<double, std::nano>(Clock::now() - t).count();
}
void require(const Status &s) {
  if (!s.ok())
    throw std::invalid_argument(s.msg);
}
int budget(int n) {
  if (n < 1 || size_t(n) > cpu_budget())
    throw std::invalid_argument("invalid emulated thread budget");
  return n;
}
Block allocate(size_t bytes) {
  auto b = block(bytes);
  if (!b)
    throw std::bad_alloc();
  return b;
}
} // namespace
Chain::Chain(const std::string &dir, double rate, int threads)
    : link_(rate), queue_(budget(threads), 0) {
  auto g = load_graph(dir + "/graph.json");
  require(g.status());
  graph_ = g.take();
  auto w = WeightStore::load(dir + "/weights.bin", graph_);
  require(w.status());
  weights_ = w.take();
  require(optimize(graph_, weights_, true));
  auto &gref = graph_;
  if (gref.inputs.size() != 1 || gref.outputs.size() != 1 || gref.nodes.empty())
    throw std::invalid_argument("expected one dense chain");
  int current = gref.inputs[0];
  for (auto &n : gref.nodes) {
    if (n.op != Op::Gemm || n.in[0] != current ||
        gref.tensors[n.in[1]].kind != Kind::Weight ||
        (n.in.size() == 3 && gref.tensors[n.in[2]].kind != Kind::Weight))
      throw std::invalid_argument(
          "expected consecutive GEMMs with constant parameters");
    current = n.out[0];
  }
  if (current != gref.outputs[0])
    throw std::invalid_argument("invalid chain output");
  require(weights_.prepack(graph_, {avx2() ? 128 : 96, 64}));
  metrics_.node_ns.resize(gref.nodes.size());
  for (auto &t : gref.tensors) {
    auto bytes_ = bytes(t.shape).value();
    sizes_.push_back(bytes_);
    const void *ptr = nullptr;
    if (t.kind == Kind::Activation) {
      buffers_.push_back(allocate(bytes_));
      ptr = buffers_.back().get();
    }
    buffers_.push_back(allocate(bytes_));
    auto remote = buffers_.back().get();
    auto layout = contiguous(t.shape);
    packed_.push_back(block(0));
    if (t.kind == Kind::Weight) {
      ptr = weights_.get(t.id);
      link_.copy(remote, ptr, bytes_);
      upload_ += bytes_;
      if (auto p = weights_.get_packed(t.id)) {
        packed_.back() = allocate(bytes_);
        link_.copy(packed_.back().get(), p->data, bytes_);
        upload_ += bytes_;
      }
    }
    host_.push_back({t.id, ptr, t.shape, layout});
    device_.push_back({t.id, remote, t.shape, layout});
  }
}
void Chain::transfer(int id, bool to_device) {
  auto src = host_[id].data, dst = device_[id].data;
  if (!to_device)
    std::swap(src, dst);
  metrics_.transfer_ns += link_.copy(const_cast<void *>(dst), src, sizes_[id]);
  ++metrics_.copies;
  metrics_.payload += sizes_[id];
}
Status Chain::execute(int i, ExecCtx &ctx) {
  auto &n = graph_.nodes[i];
  auto &slots = ctx.queue ? device_ : host_;
  TensorView args[3];
  for (size_t j = 0; j < n.in.size(); ++j)
    args[j] = slots[n.in[j]];
  auto &y = slots[n.out[0]];
  MutTensorView out{y.id, const_cast<void *>(y.data), y.shape, y.strides};
  int b = n.in[1];
  auto p = weights_.get_packed(b);
  ctx.packed = nullptr;
  if (p && p->trans == std::get<bool>(n.attrs.at("transB")) &&
      p->NR == (avx2() ? 128 : 96))
    ctx.packed =
        ctx.queue ? static_cast<const float *>(packed_[b].get()) : p->data;
  return cpu_.execute(n, {args, n.in.size()}, {&out, 1}, ctx);
}
Status Chain::run(Span<const float> input, Span<float> output,
                  std::string_view mask) {
  int x = graph_.inputs[0], y = graph_.outputs[0];
  if (input.size() != sizes_[x] / 4 || output.size() != sizes_[y] / 4)
    return {Code::ShapeMismatch, "chain input or output size"};
  if (mask.size() != graph_.nodes.size() ||
      mask.find_first_not_of("HD") != mask.npos)
    return {Code::BadFormat, "expected H or D for each layer"};
  auto begin = Clock::now();
  host_[x].data = input.p;
  host_[y].data = output.p;
  metrics_.payload = metrics_.copies = 0;
  metrics_.transfer_ns = 0;
  bool resident = false;
  ExecCtx host;
  Status status;
  for (auto &n : graph_.nodes) {
    bool remote = mask[n.id] == 'D';
    if (remote != resident)
      transfer(n.in[0], remote);
    resident = remote;
    auto start = Clock::now();
    if (remote) {
      auto task = [](void *self, int i, ExecCtx &ctx) {
        return static_cast<Chain *>(self)->execute(i, ctx);
      };
      status = queue_.submit(task, this, n.id).wait();
    } else
      status = execute(n.id, host);
    metrics_.node_ns[n.id] = ns(start);
    if (!status.ok())
      break;
  }
  if (status.ok() && resident)
    transfer(y, false);
  host_[x].data = host_[y].data = nullptr;
  metrics_.elapsed_ns = ns(begin);
  return status;
}
} // namespace astra::emulation
