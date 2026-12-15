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
#include "astra/emulation/chain.h"
#include <fstream>
TEST(Chain, TransitionsAndResidency) {
  auto root = std::getenv("ASTRA_FIXTURES");
  if (!root)
    GTEST_SKIP();
  std::string dir = std::string(root) + "/mlp";
  Chain chain(dir, 4, 1);
  std::vector<float> x(8 * 64), y(8 * 16), expected(y.size());
  auto read = [&](std::string file, std::vector<float> &v) {
    ASSERT_TRUE(std::ifstream(dir + file, std::ios::binary)
                    .read(reinterpret_cast<char *>(v.data()), 4 * v.size()));
  };
  read("/input.bin", x);
  read("/expected.bin", expected);
  EXPECT_FALSE(chain.run(x, y, "DX").ok());
  EXPECT_FALSE(chain.run(x, y, "D").ok());
  ASSERT_GT(chain.upload_bytes(), 0u);
  for (auto mask : {"DD", "DH", "HD", "HH"}) {
    ASSERT_TRUE(chain.run(x, y, mask).ok());
    auto &s = chain.metrics();
    EXPECT_EQ(s.copies, mask[0] == 'H' && mask[1] == 'H' ? 0u : 2u);
    EXPECT_EQ(s.payload,
              32u * ((mask[0] == 'D' ? 64 : 0) + (mask[1] == 'D' ? 16 : 0) +
                     (mask[0] != mask[1] ? 128 : 0)));
    EXPECT_GE(s.transfer_ns, s.payload / 4.);
    for (size_t i = 0; i < y.size(); ++i)
      ASSERT_NEAR(y[i], expected[i], 1e-5);
  }
}
