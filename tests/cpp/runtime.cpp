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
