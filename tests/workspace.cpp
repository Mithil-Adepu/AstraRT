#include "astrart/workspace.hpp"
#include "check.hpp"
using namespace astrart;
int main() {
  Workspace pool;
  auto *a = pool.acquire(0, 3, 8).data();
  auto *b = pool.acquire(1, 5, 2).data();
  CHECK(a != b);
  auto bytes = pool.reserved_bytes();
  CHECK(bytes >= 34 * sizeof(float));
  for (int i = 0; i < 100; ++i) {
    CHECK(pool.acquire(2, 1, 2).data() == a);
    CHECK(pool.acquire(3, 2, 5).data() == b);
    CHECK(pool.acquire(4, 3, 8).data() == a);
  }
  CHECK(bytes == pool.reserved_bytes() && pool.growths() == 2);
  rejects<std::invalid_argument>([&] { pool.acquire(0, 3, std::size_t(-1)); });
}
