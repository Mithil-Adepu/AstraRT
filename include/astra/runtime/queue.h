#pragma once
#include "astra/backend/backend.h"
#include "astra/memory/allocator.h"
#include <condition_variable>
#include <mutex>
#include <thread>
namespace astra {
size_t cpu_budget();
// Single producer, one command in flight. Consume its event before reuse.
class CommandQueue {
public:
  using Command = Status (*)(void *, int, ExecCtx &);
  struct CompletionEvent {
    CommandQueue *queue;
    Status wait();
  };
  CommandQueue(int threads, size_t scratch_bytes);
  ~CommandQueue();
  CompletionEvent submit(Command, void *, int);

private:
  Block scratch_;
  ExecCtx ctx_;
  std::mutex mutex_;
  std::condition_variable ready_, done_;
  enum class State { Idle, Pending, Done, Stop };
  State state_ = State::Idle;
  Command command_ = nullptr;
  void *target_ = nullptr;
  int id_ = 0;
  Status result_;
  void loop();
  std::thread worker_;
};
} // namespace astra
