#include "astra/ops/decode.h"
#include "astra/ops/ops.h"
#include <gtest/gtest.h>
using namespace astra;
TEST(Decode, FusedResidual) {
  float x[] = {1, 2, 3, 5}, delta[] = {3, 1, 2, 0}, gamma[] = {2, 1},
        beta[] = {1, 3}, out[4], ref[2];
  add_norm(x, delta, gamma, beta, out, 2, 2);
  EXPECT_EQ(x[0], 4);
  EXPECT_EQ(x[2], 5);
  for (int i : {0, 2}) {
    layernorm(x + i, gamma, beta, ref, 2, 1e-5);
    for (int j : {0, 1})
      EXPECT_NEAR(ref[j], out[i + j], 1e-6);
  }
}
TEST(Decode, OnlineRescalingAndPadding) {
  float q[] = {1, -1}, k[68] = {}, v[68] = {}, out[2];
  k[64] = 1000;
  k[65] = 1000;
  v[64] = 4;
  v[65] = 8;
  v[66] = v[67] = NAN;
  for (int i = 0; i < 32; i++)
    v[2 * i + 1] = 2;
  size_t tiles[] = {0, 32, 64};
  online_attention(q, k, v, out, 33, 2, 2, tiles);
  EXPECT_FLOAT_EQ(out[0], 4);
  EXPECT_FLOAT_EQ(out[1], 2);
}
