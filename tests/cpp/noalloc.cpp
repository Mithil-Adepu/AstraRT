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
  ASSERT_TRUE(exec.ok());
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
