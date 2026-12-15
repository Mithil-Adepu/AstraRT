#include "astra/backend/cpu_backend.h"
#include "astra/runtime/executor.h"
#include <gtest/gtest.h>
using namespace astra;
thread_local bool armed = false;
thread_local int allocations = 0;
[[gnu::noinline]] void *operator new(std::size_t n) {
  if (armed)
    ++allocations;
  auto p = std::malloc(n ? n : 1);
  if (!p)
    throw std::bad_alloc();
  return p;
}
[[gnu::noinline]] void operator delete(void *p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void *p, size_t) noexcept {
  std::free(p);
}
[[gnu::noinline]] void *operator new[](size_t n) { return ::operator new(n); }
[[gnu::noinline]] void operator delete[](void *p) noexcept {
  ::operator delete(p);
}
[[gnu::noinline]] void operator delete[](void *p, size_t) noexcept {
  ::operator delete(p);
}
TEST(Runtime, NoNew) {
  Graph g{};
  g.version = 1;
  g.inputs = {0};
  g.outputs = {4};
  for (int i = 0; i <= 4; i++) {
    g.tensors.push_back({i,
                         "x",
                         {9},
                         DType::F32,
                         i == 0   ? Kind::Input
                         : i == 4 ? Kind::Output
                                  : Kind::Activation});
    if (i)
      g.nodes.push_back({i - 1, Op::Relu, {i - 1}, {i}, {}, {}});
  }
  auto exec = Executor::create(std::move(g), {}, {},
                               std::make_unique<CpuBackend>(), {});
  ASSERT_TRUE(exec.ok()) << exec.status().msg;
  float x[9] = {2}, y[9] = {};
  TensorView in{0, x, {9}, {1}};
  MutTensorView out{4, y, {9}, {1}};
  armed = true;
  auto p = ::operator new(16);
  armed = false;
  ::operator delete(p);
  ASSERT_GT(allocations, 0);
  allocations = 0;
  armed = true;
  auto s = exec.value().run({&in, 1}, {&out, 1});
  armed = false;
  EXPECT_TRUE(s.ok());
  EXPECT_EQ(y[0], 2);
  EXPECT_EQ(allocations, 0);
}
void *operator new(size_t n, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(n);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void *p, const std::nothrow_t &) noexcept {
  ::operator delete(p);
}
#include "astra/graph/optimizer.h"
#include <cmath>
#include <fstream>
TEST(Runtime, ExportedNetworks) {
  const char *dir = std::getenv("ASTRA_FIXTURES");
  if (!dir)
    GTEST_SKIP() << "Run bench/fixtures.py and set ASTRA_FIXTURES";
  for (auto name : {"mlp", "transformer"})
    for (bool fuse : {false, true}) {
      auto root = std::string(dir) + "/" + name + "/";
      auto graph = load_graph(root + "graph.json");
      ASSERT_TRUE(graph.ok()) << graph.status().msg;
      auto g = graph.take();
      auto weights = WeightStore::load(root + "weights.bin", g);
      ASSERT_TRUE(weights.ok());
      auto w = weights.take();
      ASSERT_TRUE(optimize(g, w, fuse).ok());
      auto input = g.tensors[g.inputs[0]], output = g.tensors[g.outputs[0]];
      std::vector<float> x(numel(input.shape).value()),
          y(numel(output.shape).value(), NAN), expected(y.size());
      ASSERT_TRUE(std::ifstream(root + "input.bin", std::ios::binary)
                      .read(reinterpret_cast<char *>(x.data()), x.size() * 4));
      ASSERT_TRUE(std::ifstream(root + "expected.bin", std::ios::binary)
                      .read(reinterpret_cast<char *>(expected.data()),
                            expected.size() * 4));
      auto e = Executor::create(std::move(g), std::move(w), {},
                                std::make_unique<CpuBackend>(),
                                {1, false, true, fuse});
      ASSERT_TRUE(e.ok()) << e.status().msg;
      TensorView in{input.id, x.data(), input.shape, contiguous(input.shape)};
      MutTensorView out{output.id, y.data(), output.shape,
                        contiguous(output.shape)};
      allocations = 0;
      armed = true;
      auto s = e.value().run({&in, 1}, {&out, 1});
      armed = false;
      ASSERT_TRUE(s.ok());
      EXPECT_EQ(allocations, 0);
      for (size_t i = 0; i < y.size(); i++)
        ASSERT_NEAR(y[i], expected[i], 1e-5 + 1e-4 * std::abs(expected[i]));
    }
}
#include "gpt_fixture.h"
TEST(GPT, NoNewAcrossBucketBoundary) {
  auto engine =
      gpt::Decoder::create({5, 4, 2, 1, 8}, gpt::fixture_weights(), {2, 5});
  ASSERT_TRUE(engine.ok());
  float logits[8];
  int ids[] = {1, 2};
  allocations = 0;
  armed = true;
  auto prompt = engine.value().prefill(ids, logits);
  auto next = engine.value().decode(4, logits);
  armed = false;
  ASSERT_TRUE(prompt.ok() && next.ok());
  EXPECT_EQ(allocations, 0);
}
#include "astra/gpt/paged.h"
TEST(GPT, PageBoundaryDoesNotAllocate) {
  auto engine = gpt::PagedDecoder::create({5, 4, 2, 1, 8},
                                          gpt::fixture_weights(), {2, 5}, 2, 3);
  ASSERT_TRUE(engine.ok());
  float logits[8];
  int ids[] = {1, 2};
  auto seq = engine.value().start(ids, logits);
  ASSERT_TRUE(seq.ok());
  allocations = 0;
  armed = true;
  auto next = engine.value().append(seq.value(), 4, logits);
  armed = false;
  EXPECT_TRUE(next.ok());
  EXPECT_EQ(allocations, 0);
}
TEST(GPT, CompressedProjectionStorageAndNoNew) {
  for (auto mode : {Precision::FP16, Precision::BF16, Precision::INT8}) {
    gpt::Config cfg{5, 4, 2, 1, 8, mode};
    auto result = gpt::Decoder::create(cfg, gpt::fixture_weights(), {2, 5});
    auto paged =
        gpt::PagedDecoder::create(cfg, gpt::fixture_weights(), {2, 5}, 2, 3);
    ASSERT_TRUE(result.ok());
    ASSERT_TRUE(paged.ok());
    auto &d = result.value();
    size_t expected = mode == Precision::INT8 ? 192 + 36 * 4 : 384;
    EXPECT_EQ(d.stats().projection_bytes, expected);
    EXPECT_EQ(paged.value().stats().projection_bytes, expected);
    int ids[] = {1, 2};
    float out[8];
    auto id = paged.value().start(ids, out);
    ASSERT_TRUE(id.ok());
    allocations = 0;
    armed = true;
    auto a = d.prefill(ids, out);
    auto b = d.decode(4, out);
    auto c = paged.value().append(id.value(), 4, out);
    armed = false;
    EXPECT_TRUE(a.ok() && b.ok() && c.ok());
    EXPECT_EQ(allocations, 0);
  }
}
