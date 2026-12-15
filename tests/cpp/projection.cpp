#include "astra/ops/projection.h"
#include <gtest/gtest.h>
using namespace astra;
TEST(Projection, HalfRounding) {
  Projection p({-0.f, 0x1p-25f, 0x1p-24f, 0x1p-14f, 1.f + 0x1p-11f,
                1.f + 3 * 0x1p-11f, 65504.f},
               1, 7, Precision::FP16);
  EXPECT_EQ(p.storage_bytes(), 14u);
  EXPECT_TRUE(std::signbit(p.weight(0)));
  EXPECT_EQ(p.weight(1), 0.f);
  EXPECT_EQ(p.weight(2), 0x1p-24f);
  EXPECT_EQ(p.weight(3), 0x1p-14f);
  EXPECT_EQ(p.weight(4), 1);
  EXPECT_EQ(p.weight(5), 1 + 0x1p-9f);
  EXPECT_EQ(p.weight(6), 65504);
  EXPECT_THROW(Projection({65520.f}, 1, 1, Precision::FP16),
               std::invalid_argument);
  Projection b({1 + 0x1p-8f, 1 + 3 * 0x1p-8f}, 1, 2, Precision::BF16);
  EXPECT_EQ(b.weight(0), 1);
  EXPECT_EQ(b.weight(1), 1 + 0x1p-6f);
  EXPECT_THROW(Projection({NAN}, 1, 1, Precision::BF16), std::invalid_argument);
}
TEST(Projection, FloatAccumulation) {
  for (auto mode : {Precision::FP32, Precision::FP16, Precision::BF16}) {
    Projection p({1, 0x1p-12f, -1}, 3, 1, mode);
    float x[] = {1, 1, 1}, y[] = {NAN};
    p.apply(x, y, 1);
    EXPECT_EQ(y[0], 0x1p-12f);
  }
}
