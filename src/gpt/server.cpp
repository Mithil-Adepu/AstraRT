#include "astra/gpt/server.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <thread>
namespace astra::gpt {
using Clock = std::chrono::steady_clock;
struct Server::Impl {
  struct Request {
    std::vector<int> prompt, generated;
    size_t count, pages;
    SequenceId id = 0;
    Clock::time_point submitted = Clock::now();
    std::promise<Result<Completion>> reply;
  };
  PagedDecoder engine;
  const PoolStats pool;
  const size_t width, limit;
  std::mutex mutex;
  std::condition_variable wake;
  bool stopping = false;
  size_t outstanding = 0, reserved = 0;
  std::deque<Request> pending;
  std::vector<Request> active;
  std::vector<int> tokens;
  std::vector<SequenceId> ids;
  std::vector<float> logits;
  std::atomic<size_t> peak{0};
  std::thread worker;
  Impl(PagedDecoder d, size_t batch, size_t bound)
      : engine(std::move(d)), pool(engine.stats().pool), width(batch),
        limit(bound) {
    if (!width || width > engine.capacity() || limit < width || pool.active ||
        width > SIZE_MAX / engine.vocab())
      throw std::invalid_argument("invalid batch, queue or nonempty pool");
    active.reserve(width);
    ids.resize(width);
    tokens.resize(width);
    logits.resize(width * engine.vocab());
    worker = std::thread([this] { run(); });
  }
  ~Impl() {
    {
      std::lock_guard<std::mutex> guard(mutex);
      stopping = true;
    }
    wake.notify_one();
    worker.join();
  }
  Result<Ticket> submit(std::vector<int> prompt, size_t count) {
    using R = Result<Ticket>;
    if (prompt.empty() || prompt.size() > engine.capacity() || !count ||
        count - 1 > engine.capacity() - prompt.size() ||
        std::any_of(prompt.begin(), prompt.end(), [&](int t) {
          return t < 0 || size_t(t) >= engine.vocab();
        }))
      return R::err({Code::BadFormat, "invalid prompt or generation length"});
    size_t pages = 1 + (prompt.size() + count - 2) / pool.block_tokens;
    if (pages > pool.blocks)
      return R::err({Code::OOM, "request exceeds KV pool"});
    std::lock_guard<std::mutex> guard(mutex);
    if (stopping || outstanding >= limit)
      return R::err({Code::OOM, "serving queue full"});
    Request r;
    r.prompt = std::move(prompt);
    r.generated.reserve(count);
    r.count = count;
    r.pages = pages;
    auto ticket = r.reply.get_future();
    pending.push_back(std::move(r));
    ++outstanding;
    wake.notify_one();
    return R::ok(std::move(ticket));
  }
  void finish(size_t row, Status s) {
    auto &r = active[row];
    if (r.id) {
      auto released = engine.release(r.id);
      ASTRA_ASSERT(released.ok());
    }
    reserved -= r.pages;
    {
      std::lock_guard<std::mutex> guard(mutex);
      --outstanding;
    }
    using R = Result<Completion>;
    double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - r.submitted)
            .count();
    r.reply.set_value(s.ok() ? R::ok({std::move(r.generated), ms})
                             : R::err(std::move(s)));
    active.erase(active.begin() + row);
  }
  void sample(size_t row, Span<float> scores) {
    auto &r = active[row];
    r.generated.push_back(
        int(std::max_element(scores.begin(), scores.end()) - scores.begin()));
    if (r.generated.size() == r.count)
      finish(row, {});
  }
  void run() {
    const size_t v = engine.vocab();
    for (;;) {
      size_t previous = active.size();
      {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock, [&] {
          return stopping || !pending.empty() || !active.empty();
        });
        if (stopping && pending.empty() && active.empty())
          return;
        // FIFO, reserving the full future footprint prevents growth deadlocks.
        while (active.size() < width && !pending.empty() &&
               pending.front().pages <= pool.blocks - reserved) {
          reserved += pending.front().pages;
          active.push_back(std::move(pending.front()));
          pending.pop_front();
        }
      }
      for (size_t i = active.size(); i-- > previous;) {
        Span<float> scores{logits.data(), v};
        auto start = engine.start(active[i].prompt, scores);
        if (!start.ok()) {
          finish(i, start.status());
          continue;
        }
        active[i].id = start.take();
        sample(i, scores);
      }
      size_t n = active.size();
      if (!n)
        continue;
      peak.store(std::max(peak.load(), n));
      for (size_t i = 0; i < n; ++i) {
        ids[i] = active[i].id;
        tokens[i] = active[i].generated.back();
      }
      auto s = engine.append_batch({ids.data(), n}, {tokens.data(), n},
                                   {logits.data(), n * v});
      // Erase completed rows back to front to preserve the logits mapping.
      for (size_t i = n; i-- > 0;) {
        if (s.ok())
          sample(i, {logits.data() + i * v, v});
        else
          finish(i, s);
      }
    }
  }
};
Server::Server(PagedDecoder d, size_t width, size_t limit)
    : impl(std::make_unique<Impl>(std::move(d), width, limit)) {}
Server::~Server() = default;
Result<Ticket> Server::submit(std::vector<int> prompt, size_t count) {
  return impl->submit(std::move(prompt), count);
}
size_t Server::peak_batch() const { return impl->peak.load(); }
} // namespace astra::gpt
