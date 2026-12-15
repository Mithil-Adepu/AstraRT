#pragma once
#include "paged.h"
#include <future>
namespace astra::gpt {
struct Completion {
  std::vector<int> tokens;
  double latency_ms;
};
using Ticket = std::future<Result<Completion>>;
class Server {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  // Takes exclusive ownership of an empty pool. Destruction drains all tickets.
  Server(PagedDecoder engine, size_t max_batch, size_t max_outstanding);
  ~Server();
  Result<Ticket> submit(std::vector<int> prompt, size_t count);
  size_t peak_batch() const;
};
} // namespace astra::gpt
