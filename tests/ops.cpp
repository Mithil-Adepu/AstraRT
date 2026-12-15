#include "astrart/ops.hpp"
#include "check.hpp"
using namespace astrart;
int main() {
  Tensor a({2, 3}), b({3, 2}), c({2, 2}), bias({2});
  for (int i = 0; i < 6; i++)
    a.data()[i] = b.data()[i] = i + 1;
  matmul(a, b, c);
  CHECK(c.data()[0] == 22 && c.data()[1] == 28 && c.data()[2] == 49 &&
        c.data()[3] == 64);
  bias.data()[0] = -30;
  add_bias(c, bias);
  relu(c);
  CHECK(c.data()[0] == 0 && c.data()[1] == 28 && c.data()[2] == 19);
  rejects<std::invalid_argument>([&] { matmul(a, a, c); });
  rejects<std::invalid_argument>([&] { matmul(c, c, c); });
  rejects<std::invalid_argument>([&] { add_bias(a, bias); });
  for (unsigned d : {1, 31, 32, 33, 65}) {
    Tensor x({d, 37}), w({37, d + 2}), ref({d, d + 2}), got({d, d + 2});
    for (std::size_t i = 0; i < x.size(); i++)
      x.data()[i] = int(i % 11) - 3;
    for (std::size_t i = 0; i < w.size(); i++)
      w.data()[i] = int(i % 7) - 4;
    matmul(x, w, ref, Kernel::Reference);
    for (int repeat = 0; repeat < 2; ++repeat) {
      matmul(x, w, got);
      for (std::size_t i = 0; i < ref.size(); ++i)
        CHECK(got.data()[i] == ref.data()[i]);
    }
  }
}
