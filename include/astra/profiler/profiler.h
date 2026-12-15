#pragma once
#include "astra/core/node.h"
#include <chrono>
namespace astra {
struct Counters {
  uint64_t bytes_in = 0, bytes_out = 0, ns = 0;
};
struct Event {
  Op op;
  int node_id;
  Counters counters{};
  uint64_t ts = 0, pack_ns = 0;
};
class Scope {
  Event *event;
  static uint64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

public:
  explicit Scope(Event *e) : event(e) {
    if (e)
      e->ts = now();
  }
  ~Scope() {
    if (event)
      event->counters.ns = now() - event->ts;
  }
};
Status dump_chrome_trace(const std::vector<Event> &events,
                         const std::string &path);
} // namespace astra
