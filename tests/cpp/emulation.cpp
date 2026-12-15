#include "astra/emulation/link.h"
#include <gtest/gtest.h>
#include <limits>
using namespace astra::emulation;
TEST(Link, RealCopyAndRateFloor) {
  EXPECT_THROW(Link(0), std::invalid_argument);
  EXPECT_THROW(Link(std::numeric_limits<double>::quiet_NaN()),
               std::invalid_argument);
  std::vector<unsigned char> in(4096, 17), out(in.size());
  Link bus(0.01);
  EXPECT_EQ(bus.copy(nullptr, nullptr, 0), 0);
  EXPECT_GE(bus.copy(out.data(), in.data(), in.size()), 409600);
  EXPECT_EQ(in, out);
  in[0] = 1;
  EXPECT_EQ(out[0], 17);
}
