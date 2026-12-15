#include "astra/gpt/decoder.h"
#include <gtest/gtest.h>
using namespace astra;
using namespace astra::gpt;
TEST(GPT, State) {
  Weights w;
  auto add = [&](std::string key, Shape s) {
    w[key] = {s, std::vector<float>(numel(s).value(), 0.f)};
  };
  add("token.weight", {8, 4});
  add("position.weight", {5, 4});
  for (std::string n : {"final", "blocks.0.ln1", "blocks.0.ln2"}) {
    add(n + ".weight", {4});
    add(n + ".bias", {4});
  }
  add("blocks.0.qkv.weight", {4, 12});
  add("blocks.0.proj.weight", {4, 4});
  add("blocks.0.up.weight", {4, 16});
  add("blocks.0.down.weight", {16, 4});
  Config c{5, 4, 2, 1, 8};
  EXPECT_FALSE(Decoder::create(c, w, {2, 2, 5}).ok());
  EXPECT_FALSE(Decoder::create(c, {}, {5}).ok());
  auto res = Decoder::create(c, std::move(w), {2, 5});
  ASSERT_TRUE(res.ok()) << res.status().msg;
  auto d = res.take();
  float out[8] = {};
  int ids[] = {2, 3};
  EXPECT_FALSE(d.decode(0, out).ok());
  ASSERT_TRUE(d.prefill(ids, out).ok());
  EXPECT_EQ(d.stats().bucket, 2u);
  EXPECT_FALSE(d.decode(-1, out).ok());
  EXPECT_EQ(d.stats().position, 2u);
  for (int i = 0; i < 3; i++)
    EXPECT_TRUE(d.decode(i, out).ok());
  EXPECT_EQ(d.stats().bucket, 5u);
  EXPECT_FALSE(d.decode(0, out).ok());
  EXPECT_EQ(d.stats().kv_bytes, 160u);
  d.reset();
  EXPECT_FALSE(d.decode(0, out).ok());
}
