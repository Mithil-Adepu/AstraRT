#include "astra/ops/ops.h"
#include <cmath>
#include <gtest/gtest.h>
using namespace astra;
TEST(Ops, Reference) {
  float a[] = {1, 2, 3, 4}, b[] = {1, 2, 3, 4}, c[4];
  for (int v : {1, 2}) {
    gemm({a, b, c, 2, 2, 2, true, 2}, v);
    EXPECT_EQ(c[0], 10);
    EXPECT_EQ(c[3], 50);
    gemm({a, b, c, 2, 2, 2}, v);
    EXPECT_EQ(c[0], 7);
    EXPECT_EQ(c[3], 22);
  }
  float bias[] = {-8, 2};
  add(c, bias, c, 4, 2);
  relu(c, c, 4);
  EXPECT_EQ(c[0], 0);
  EXPECT_EQ(c[3], 24);
}
TEST(Ops, WideOutputAndPoison) {
  std::vector<float> a(14, 1), b(7 * 2051, 2), c(2 * 2051);
  for (int v : {1, 2}) {
    std::fill(c.begin(), c.end(), NAN);
    gemm({a.data(), b.data(), c.data(), 2, 2051, 7}, v);
    for (float val : c)
      ASSERT_EQ(val, 14.f);
  }
}
