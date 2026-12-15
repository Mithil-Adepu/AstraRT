#pragma once
#include "assert.h"
#include <string>
#include <utility>
#include <variant>
namespace astra {
enum class Code {
  Ok,
  BadFormat,
  BadVersion,
  BadCrc,
  ShapeMismatch,
  UnsupportedOp,
  OOM,
  Internal
};
struct Status {
  Code code = Code::Ok;
  std::string msg;
  bool ok() const { return code == Code::Ok; }
};
template <class T> class Result {
  std::variant<Status, T> v_;
  explicit Result(T &&v) : v_(std::move(v)) {}
  explicit Result(Status s) : v_(std::move(s)) {}

public:
  static Result ok(T &&v) { return Result(std::move(v)); }
  static Result err(Status s) {
    ASTRA_ASSERT(!s.ok());
    return Result(std::move(s));
  }
  bool ok() const { return v_.index() == 1; }
  const Status &status() const {
    static const Status success;
    return ok() ? success : std::get<0>(v_);
  }
  T &value() {
    ASTRA_ASSERT(ok());
    return std::get<1>(v_);
  }
  T &&take() { return std::move(value()); }
};
} // namespace astra
