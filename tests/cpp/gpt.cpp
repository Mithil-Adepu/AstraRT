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
#include "astra/gpt/paged.h"
TEST(GPT, ReclaimAfterExhaustion) {
  Config c{5, 4, 2, 1, 8};
  auto engine = PagedDecoder::create(c, fixture_weights(), {2, 5}, 2, 2);
  ASSERT_TRUE(engine.ok());
  auto d = engine.take();
  float out[8];
  int prompt[] = {1, 2};
  auto a = d.start(prompt, out).take(), b = d.start(prompt, out).take();
  EXPECT_EQ(d.stats().kv_bytes, 128u);
  EXPECT_EQ(d.append(a, 3, out).code, Code::OOM);
  EXPECT_TRUE(d.release(b).ok());
  EXPECT_FALSE(d.append(b, 4, out).ok());
  EXPECT_TRUE(d.append(a, 4, out).ok());
  EXPECT_EQ(d.stats().pool.tokens, 3u);
  EXPECT_TRUE(d.consistent());
  EXPECT_TRUE(d.release(a).ok());
  EXPECT_EQ(d.stats().pool.free_blocks, 2u);
}
#include <atomic>
#include <thread>
TEST(GPT, ReleaseSerializesWithAppend) {
  auto engine =
      PagedDecoder::create({5, 4, 2, 1, 8}, fixture_weights(), {2, 5}, 1, 5);
  ASSERT_TRUE(engine.ok());
  auto d = engine.take();
  int ids[] = {1, 2};
  float out[8];
  for (int round = 0; round < 100; ++round) {
    auto id = d.start(ids, out).take();
    std::atomic<bool> go{false};
    Status status;
    std::thread worker([&] {
      float logits[8];
      while (!go.load())
        std::this_thread::yield();
      status = d.append(id, 3, logits);
    });
    go = true;
    EXPECT_TRUE(d.release(id).ok());
    auto fresh = d.start(ids, out);
    worker.join();
    ASSERT_TRUE(fresh.ok());
    EXPECT_TRUE(status.ok() || status.code == Code::BadFormat);
    EXPECT_EQ(d.stats().pool.tokens, 2u);
    EXPECT_TRUE(d.consistent());
    EXPECT_TRUE(d.release(fresh.value()).ok());
  }
}
