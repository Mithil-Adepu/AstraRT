#include "astra/memory/allocator.h"
#include <gtest/gtest.h>
using namespace astra;
TEST(Allocator, Accounting) {
  SystemAllocator sys;
  ArenaAllocator arena(256);
  for (IAllocator *a : std::array<IAllocator *, 2>{&sys, &arena}) {
    EXPECT_FALSE(a->alloc(SIZE_MAX));
    EXPECT_FALSE(a->alloc(9, 3));
    auto p = a->alloc(11, 128);
    ASSERT_TRUE(p);
    EXPECT_EQ(uintptr_t(p) % 128, 0u);
    auto q = a->alloc(1);
    ASSERT_TRUE(q);
    a->free(p);
    a->free(q);
    EXPECT_EQ(a->stats().peak, 12u);
  }
  EXPECT_EQ(sys.stats().live, 0u);
  EXPECT_EQ(arena.stats().live, 12u);
  EXPECT_FALSE(arena.alloc(256));
  arena.reset();
  EXPECT_TRUE(arena.alloc(256));
}
#include "astra/memory/pool.h"
TEST(Allocator, SplitCoalesce) {
  FreeListPool pool(256);
  auto p = pool.alloc(64), q = pool.alloc(128);
  pool.free(p);
  EXPECT_EQ(pool.external_frag(), .5);
  pool.free(q);
  EXPECT_EQ(pool.external_frag(), 0);
  EXPECT_TRUE(pool.alloc(256));
  EXPECT_FALSE(pool.alloc(1));
}
