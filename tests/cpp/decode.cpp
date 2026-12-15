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
TEST(Decode, NonAdjacentPages) {
  size_t blocks[] = {3, 0, 5, 1, 6, 4}, tiles[] = {0, 32};
  KVLayout layout{blocks, 7};
  float q[] = {1, 2, -1, .5}, keys[148], values[148], k[196], v[196], a[4],
        b[4];
  std::fill_n(k, 196, NAN);
  std::fill_n(v, 196, NAN);
  for (int i = 0; i < 148; i++) {
    auto offset = layout.row(i / 4) * 4 + i % 4;
    k[offset] = keys[i] = std::sin(float(i));
    v[offset] = values[i] = std::cos(float(i));
  }
  online_attention(q, keys, values, a, 37, 4, 2, tiles);
  online_attention(q, k, v, b, 37, 4, 2, tiles, layout);
  for (int i = 0; i < 4; i++)
    EXPECT_NEAR(a[i], b[i], 1e-6);
}
