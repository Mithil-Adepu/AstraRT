#include "astra/memory/planner.h"
#include "astra/memory/pool.h"
#include "astra/ops/ops.h"
#include "harness.h"
#include <cstdio>
using namespace astra;
// Replay the four internal buffers of the unfused [8,64,128,16] MLP.
double replay(IAllocator &allocator, bool compute) {
  float *prev = nullptr;
  double frag = 0;
  float x[512] = {}, w[8192] = {}, b[128] = {}, out[128];
  for (int i = 0; i < 4; i++) {
    auto cur = static_cast<float *>(allocator.alloc(i == 3 ? 512 : 4096));
    ASTRA_ASSERT(cur);
    if (compute) {
      if (i == 0)
        gemm({x, w, cur, 8, 128, 64}, 2);
      if (i == 1)
        add(prev, b, cur, 1024, 128);
      if (i == 2)
        relu(prev, cur, 1024);
      if (i == 3) {
        gemm({prev, w, cur, 8, 16, 128}, 2);
        add(cur, b, out, 128, 16);
        asm volatile("" ::"r"(out) : "memory");
      }
    }
    allocator.free(prev);
    prev = cur;
    if (compute)
      if (auto pool = dynamic_cast<FreeListPool *>(&allocator))
        frag = std::max(frag, pool->external_frag());
  }
  allocator.free(prev);
  return frag;
}
int main() {
  SystemAllocator sys;
  FreeListPool pool(12288);
  ArenaAllocator arena(8192);
  puts("method,peak_bytes,allocations,max_external_frag,median_us,p95_us,cv,"
       "attempts");
  for (IAllocator *a : std::array<IAllocator *, 3>{&sys, &pool, &arena}) {
    bool planned = a == &arena;
    auto frag = planned ? 0 : replay(*a, true);
    if (planned)
      ASTRA_ASSERT(arena.alloc(8192));
    auto stats = a->stats();
    auto t = bench::measure(501, [&] {
      if (planned) {
        arena.reset();
        arena.alloc(8192);
      } else
        replay(*a, false);
      return a;
    });
    printf("%s,%zu,%zu,%.3f,%.4f,%.4f,%.2f,%d\n",
           planned     ? "arena"
           : a == &sys ? "system"
                       : "pool",
           stats.peak, stats.n_alloc, frag, t.median, t.p95, t.cv, t.attempts);
  }
}
