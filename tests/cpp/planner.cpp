#include "astra/memory/planner.h"
#include <gtest/gtest.h>
using namespace astra;
TEST(Plan, BoundsAndOverlap) {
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
  ScratchReq r{{1, 80, 0, 0}};
  auto res = plan_memory(g, {64, false}, r);
  ASSERT_TRUE(res.ok());
  auto p = res.take();
  EXPECT_EQ(p.activation_bytes, 128u);
  EXPECT_EQ(p.lb_raw, 72u);
  EXPECT_EQ(p.lb_aligned, 128u);
  EXPECT_EQ(p.arena_bytes, 208u);
  EXPECT_EQ(p.handle[1].offset, p.handle[3].offset);
  p.handle[1].offset = 128;
  EXPECT_FALSE(check_plan(g, p, r).ok());
  p.handle[1].offset = 3;
  EXPECT_FALSE(check_plan(g, p, r).ok());
  g.nodes[1].op = Op::Add;
  g.nodes[1].in.push_back(0);
  p.handle[1] = p.handle[2];
  EXPECT_FALSE(check_plan(g, p, r).ok());
  g.nodes[1] = {1, Op::Reshape, {1}, {2}, {{"shape", std::vector<int64_t>{9}}},
                {}};
  auto alias = plan_memory(g, {}, r);
  ASSERT_TRUE(alias.ok());
  EXPECT_EQ(alias.value().handle[1].offset, alias.value().handle[2].offset);
}
