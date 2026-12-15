#include "astra/gpt/pages.h"
#include <gtest/gtest.h>
#include <random>
using namespace astra::gpt;
TEST(Pages, AtomicGrowthAndReuse) {
  PageDirectory pool(3, 3, 8);
  auto a = pool.create(3).take(), b = pool.create(4).take();
  EXPECT_EQ(pool.stats().tail_tokens, 2u);
  EXPECT_FALSE(pool.append(a).ok());
  EXPECT_EQ(pool.length(a), 3u);
  EXPECT_FALSE(pool.create(2).ok());
  EXPECT_TRUE(pool.consistent());
  EXPECT_TRUE(pool.append(b).ok());
  auto page = pool.table(b)[1];
  ASSERT_TRUE(pool.release(b).ok());
  ASSERT_TRUE(pool.append(a).ok());
  EXPECT_EQ(pool.table(a)[1], page);
  EXPECT_FALSE(pool.release(b).ok());
  EXPECT_FALSE(pool.append(b).ok());
  EXPECT_TRUE(pool.consistent());
}
TEST(Pages, Churn) {
  PageDirectory pool(7, 23, 61);
  std::vector<SequenceId> ids;
  std::mt19937 rng(42);
  for (int i = 0; i < 5000; i++) {
    if (ids.empty() || rng() % 3 == 0) {
      auto r = pool.create(1 + rng() % 61);
      if (r.ok())
        ids.push_back(r.take());
    } else {
      auto j = rng() % ids.size();
      if (rng() % 2)
        pool.append(ids[j]);
      else {
        ASSERT_TRUE(pool.release(ids[j]).ok());
        ids.erase(ids.begin() + j);
      }
    }
    ASSERT_TRUE(pool.consistent());
  }
  for (auto id : ids)
    ASSERT_TRUE(pool.release(id).ok());
  EXPECT_EQ(pool.stats().free_blocks, 23u);
}
TEST(Pages, ImmutableSharedPrefix) {
  PageDirectory pool(2, 4, 6);
  auto a = pool.create(4).take();
  auto b = pool.fork(a).take();
  EXPECT_EQ(pool.stats().free_blocks, 2u);
  ASSERT_TRUE(pool.append(a).ok());
  EXPECT_FALSE(pool.fork(a).ok());
  ASSERT_TRUE(pool.append(b).ok());
  EXPECT_NE(pool.table(a)[2], pool.table(b)[2]);
  EXPECT_EQ(pool.table(a)[1], pool.table(b)[1]);
  EXPECT_EQ(pool.stats().tail_tokens, 2u);
  ASSERT_TRUE(pool.release(a).ok());
  EXPECT_TRUE(pool.consistent());
  EXPECT_EQ(pool.stats().free_blocks, 1u);
  ASSERT_TRUE(pool.release(b).ok());
  EXPECT_EQ(pool.stats().free_blocks, 4u);
  EXPECT_TRUE(pool.consistent());
}
