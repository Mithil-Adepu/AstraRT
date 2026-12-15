#include "astra/gpt/decoder.h"
#include "gpt_fixture.h"
#include <gtest/gtest.h>
using namespace astra;
using namespace astra::gpt;
TEST(GPT, State) {
  auto w = fixture_weights();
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
