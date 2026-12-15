#include "astrart/tensor.hpp"
#include "check.hpp"
using namespace astrart;
int main() {
  Tensor x({2, 3, 4});
  CHECK(x.size() == 24);
  x.at({1, 1, 2}) = 7;
  auto y = x;
  auto p = x.data();
  x.reshape({4, 6});
  CHECK(p == x.data() && x.at({3, 0}) == 7);
  x.data()[18] = 0;
  CHECK(y.data()[18] == 7);
  rejects<std::out_of_range>([&] { x.at({0, 6}); });
  rejects<std::invalid_argument>([&] { x.reshape({3}); });
  rejects<std::invalid_argument>([] { Tensor t({1, 0}); });
  rejects<std::length_error>([] { Tensor t({2, std::size_t(-1)}); });
}
