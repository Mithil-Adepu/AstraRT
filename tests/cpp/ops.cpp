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
TEST(Ops, Panels) {
  for (size_t n : {1, 7, 63, 65, 127}) {
    size_t m = n + 2, k = n + 4;
    std::vector<float> a(m * k), b(k * n), ref(m * n), out(m * n + 1);
    for (size_t i = 0; i < a.size(); ++i)
      a[i] = (int(i % 13) - 6) * .09f;
    for (size_t i = 0; i < b.size(); ++i)
      b[i] = (int(i % 7) - 3) * .08f;
    for (bool trans : {false, true}) {
      Gemm g{a.data(), b.data(), ref.data(), m, n, k, trans, .7f};
      gemm(g, 1);
      g.c = out.data() + 1;
      g.threads = 2;
      for (int v : {2, 3, 4, 5, 6}) {
        std::fill(out.begin(), out.end(), NAN);
        gemm(g, v);
        for (size_t i = 0; i < ref.size(); i++)
          ASSERT_NEAR(ref[i], out[i + 1], 1e-5 + 1e-4 * std::abs(ref[i]));
      }
    }
  }
}
TEST(Ops, StableRows) {
  float x[] = {10000, 10000}, y[2], gamma[] = {1, 1}, bias[] = {3, 4};
  softmax(x, y, 2);
  EXPECT_EQ(y[0], .5f);
  layernorm(x, gamma, bias, y, 2, 1e-5);
  EXPECT_EQ(y[1], 4);
  EXPECT_NEAR(gelu(1, 0), .841345, 1e-6);
  EXPECT_NEAR(gelu(1, 1), .841192, 1e-6);
}
