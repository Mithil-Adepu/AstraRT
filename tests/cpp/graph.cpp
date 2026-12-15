#include "astra/graph/graph.h"
#include <gtest/gtest.h>
using namespace astra;
TEST(Graph, SSA) {
  Graph g{{{0, "x", {2}, DType::F32, Kind::Input},
           {1, "y", {2}, DType::F32, Kind::Output}},
          {{0, Op::Relu, {0}, {1}, {}, {}}},
          {0},
          {1},
          1};
  EXPECT_TRUE(infer_shapes(g).ok());
  g.tensors[1].shape = {3};
  EXPECT_EQ(infer_shapes(g).code, Code::ShapeMismatch);
  g.nodes[0].in = {1};
  EXPECT_FALSE(g.validate().ok());
  g.nodes[0].in = {99};
  EXPECT_FALSE(g.validate().ok());
  EXPECT_FALSE(load_graph("/dev/null").ok());
}
