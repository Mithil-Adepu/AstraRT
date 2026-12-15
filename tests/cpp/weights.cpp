#include "astra/memory/weight_store.h"
#include <fstream>
#include <gtest/gtest.h>
using namespace astra;
TEST(Weights, Header) {
  Graph g{{{0, "x", {2}, DType::F32, Kind::Input},
           {1, "y", {2}, DType::F32, Kind::Output}},
          {{0, Op::Relu, {0}, {1}, {}, {}}},
          {0},
          {1},
          1};
  uint32_t header[] = {0x57545341, 1, 0x01020304, 1, 0};
  std::ofstream("test.bin", std::ios::binary)
      .write(reinterpret_cast<char *>(header), sizeof(header));
  EXPECT_TRUE(WeightStore::load("test.bin", g).ok());
  EXPECT_FALSE(WeightStore::load("/dev/null", g).ok());
}
