#include "astra/profiler/profiler.h"
#include <fstream>
#include <iomanip>
namespace astra {
Status dump_chrome_trace(const std::vector<Event> &events,
                         const std::string &path) {
  if (events.empty() || !events.back().ts)
    return {Code::BadFormat, "enable profiling and run first"};
  constexpr const char *names[] = {
      "Gemm",    "MatMul",    "Add",     "Relu",      "Gelu",
      "Softmax", "LayerNorm", "Reshape", "Transpose", "Contiguous"};
  std::ofstream out(path);
  out << std::fixed << std::setprecision(3) << "[";
  bool first = true;
  for (auto &e : events) {
    if (!first)
      out << ",";
    first = false;
    auto &c = e.counters;
    out << R"({"ph":"X","pid":1,"tid":1,"name":")" << names[int(e.op)]
        << R"(","ts":)" << (e.ts - events.front().ts) / 1000. << R"(,"dur":)"
        << c.ns / 1000. << R"(,"args":{"node_id":)" << e.node_id
        << R"(,"bytes_in":)" << c.bytes_in << R"(,"bytes_out":)" << c.bytes_out
        << R"(,"pack_ns":)" << e.pack_ns << "}}";
  }
  out << "]";
  out.close();
  if (!out)
    return {Code::Internal, "trace write failed"};
  return {};
}
} // namespace astra
