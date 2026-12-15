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
