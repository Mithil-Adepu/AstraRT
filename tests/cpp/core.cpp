#include "astra/core/tensor.h"
#include <gtest/gtest.h>
using namespace astra;
TEST(Core, Move) {
  auto r = Result<std::unique_ptr<int>>::ok(std::make_unique<int>(8));
  EXPECT_EQ(*r.take(), 8);
  auto e = Result<int>::err({Code::OOM, "oom"});
  EXPECT_DEATH(e.value(), "");
}
TEST(Core, Span) {
  int a[] = {1, 2};
  Span<const int> v(a);
  EXPECT_EQ(v.subspan(1, 1)[0], 2);
  EXPECT_DEATH(v[2], "");
  EXPECT_DEATH(v.subspan(1, SIZE_MAX), "");
}
TEST(Core, Shape) {
  EXPECT_FALSE(bytes({0}).ok());
  EXPECT_FALSE(bytes({INT64_MAX, 3}).ok());
  EXPECT_FALSE(bytes({INT64_MAX}).ok());
  auto n = bytes({2, 3});
  EXPECT_EQ(n.value(), 24u);
  EXPECT_FALSE(is_contiguous({2, 3}, {1, 2}));
  EXPECT_EQ(contiguous({2, 3}), Shape({3, 1}));
}
TEST(Core, ConstViewAndBounds) {
  const std::vector<int> data = {4, 5};
  Span<const int> a(data);
  std::array<int, 2> values = {1, 2};
  Span<int> b(values);
  b[1] = a[0];
  EXPECT_EQ(values[1], 4);
  EXPECT_FALSE(bytes({}).ok());
  EXPECT_FALSE(numel({-1, 3}).ok());
  float item = 1;
  TensorView view{0, &item, {1}, {1}};
  static_assert(std::is_same_v<decltype(view.as<float>()), const float *>);
  EXPECT_EQ(*view.as<float>(), 1.f);
  EXPECT_TRUE(is_contiguous({2, 1, 4}, {4, 99, 1}));
}
