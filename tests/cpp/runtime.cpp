#include "astra/backend/cpu_backend.h"
#include "astra/runtime/executor.h"
#include <cmath>
#include <gtest/gtest.h>
using namespace astra;
TEST(Runtime, Poison) {
  Graph g{{{0, "x", {2}, DType::F32, Kind::Input},
           {1, "y", {2}, DType::F32, Kind::Output}},
          {{0, Op::Relu, {0}, {1}, {}, {}}},
          {0},
          {1},
          1};
  auto exec = Executor::create(std::move(g), {}, {},
                               std::make_unique<CpuBackend>(), {});
  ASSERT_TRUE(exec.ok());
  float x[] = {-3, 4}, y[] = {NAN, NAN};
  TensorView in{0, x, {2}, {1}};
  MutTensorView out{1, y, {2}, {1}};
  EXPECT_TRUE(exec.value().run({&in, 1}, {&out, 1}).ok());
  EXPECT_EQ(y[0], 0);
  EXPECT_EQ(y[1], 4);
  in.strides = {2};
  EXPECT_FALSE(exec.value().run({&in, 1}, {&out, 1}).ok());
}
TEST(Runtime, Staging) {
  Graph g{{{0, "x", {2}, DType::F32, Kind::Input},
           {1, "y", {2}, DType::F32, Kind::Output}},
          {{0, Op::Relu, {0}, {1}, {}, {}}},
          {0},
          {1},
          1};
  auto e = Executor::create(std::move(g), {}, {},
                            std::make_unique<CpuBackend>(), {1, true});
  ASSERT_TRUE(e.ok());
  float x[] = {-3, 0, 4}, y[] = {NAN, 8, NAN};
  TensorView in{0, x, {2}, {2}};
  MutTensorView out{1, y, {2}, {2}};
  EXPECT_TRUE(e.value().run({&in, 1}, {&out, 1}).ok());
  EXPECT_EQ(y[0], 0);
  EXPECT_EQ(y[1], 8);
  EXPECT_EQ(y[2], 4);
  EXPECT_EQ(e.value().io_copy_bytes, 16u);
}
#include "astra/runtime/queue.h"
TEST(Runtime, QueueCompletionAndReuse) {
  CommandQueue q(1, 64);
  int output = 0;
  auto fn = [](void *p, int value, ExecCtx &ctx) -> Status {
    if (!ctx.queue || !ctx.scratch || ctx.scratch_bytes != 64)
      return {Code::Internal, "missing context"};
    *static_cast<int *>(p) = value;
    return value == 0 ? Status{Code::BadFormat, "zero"} : Status{};
  };
  for (int i = 0; i < 100; ++i) {
    auto done = q.submit(fn, &output, i);
    ASSERT_EQ(done.wait().ok(), i != 0);
    ASSERT_EQ(output, i);
  }
}
