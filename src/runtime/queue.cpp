#include "astra/runtime/queue.h"
#include <fstream>
#ifdef __linux__
#include <sched.h>
#endif
namespace astra {
size_t cpu_budget() {
  size_t cores = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0)
    cores = std::min(cores, size_t(CPU_COUNT(&cpus)));
  std::ifstream limit("/sys/fs/cgroup/cpu.max");
  size_t quota, period;
  if (limit >> quota >> period && period)
    cores = std::min(cores, std::max(size_t(1), quota / period));
#endif
  return cores;
}
CommandQueue::CommandQueue(int threads, size_t bytes)
    : scratch_(block(bytes)), ctx_{threads, scratch_.get(), bytes} {
  if (bytes && !scratch_)
    throw std::bad_alloc();
  ctx_.queue = this;
  worker_ = std::thread([this] { loop(); });
}
CommandQueue::~CommandQueue() {
  {
    std::unique_lock<std::mutex> guard(mutex_);
    done_.wait(guard, [&] { return state_ != State::Pending; });
    state_ = State::Stop;
  }
  ready_.notify_one();
  worker_.join();
}
CommandQueue::CompletionEvent CommandQueue::submit(Command fn, void *object,
                                                   int id) {
  {
    std::lock_guard<std::mutex> guard(mutex_);
    ASTRA_ASSERT(fn && state_ == State::Idle);
    command_ = fn;
    target_ = object;
    id_ = id;
    state_ = State::Pending;
  }
  ready_.notify_one();
  return {this};
}
Status CommandQueue::CompletionEvent::wait() {
  std::unique_lock<std::mutex> lock(queue->mutex_);
  queue->done_.wait(lock, [&] { return queue->state_ == State::Done; });
  queue->state_ = State::Idle;
  return std::move(queue->result_);
}
void CommandQueue::loop() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    ready_.wait(lock, [&] {
      return state_ == State::Pending || state_ == State::Stop;
    });
    if (state_ == State::Stop)
      return;
    lock.unlock();
    try {
      result_ = command_(target_, id_, ctx_);
    } catch (...) {
      result_ = {Code::Internal, "worker failed"};
    }
    lock.lock();
    state_ = State::Done;
    done_.notify_one();
  }
}
} // namespace astra
