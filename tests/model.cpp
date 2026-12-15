#include "astrart/model.hpp"
#include "check.hpp"
using namespace astrart;
int main() {
  Dense layer{Tensor({2, 2}), Tensor({2}), true};
  layer.weights.at({0, 1}) = layer.weights.at({1, 0}) = 1;
  layer.bias.data()[0] = -1;
  Dense last = layer;
  last.activate = false;
  Session model({layer, layer, layer, last});
  Tensor x({1, 2}), y({1, 2});
  x.data()[0] = 4;
  for (int i = 0; i < 100; ++i) {
    model.run(x, y);
    CHECK(y.data()[0] == 2 && y.data()[1] == 0);
  }
  CHECK(model.workspace().growths() == 2);
  x.data()[0] = 0;
  model.run(x, y);
  CHECK(y.data()[0] == -1);
  rejects<std::invalid_argument>([&] { model.run(x, x); });
  rejects<std::invalid_argument>([] { Session s({}); });
  rejects<std::invalid_argument>(
      [&] { Session s({layer, {Tensor({3, 2}), Tensor({2})}}); });
}
