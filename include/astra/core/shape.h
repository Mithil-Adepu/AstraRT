#pragma once
#include "status.h"
#include <algorithm>
#include <array>
#include <cstdint>
namespace astra {
template <class T, size_t N> class SmallVec {
  std::array<T, N> data_{};
  size_t n_ = 0;

public:
  SmallVec() = default;
  SmallVec(std::initializer_list<T> xs) {
    for (auto x : xs)
      push_back(x);
  }
  void push_back(T x) {
    ASTRA_ASSERT(n_ < N);
    data_[n_++] = x;
  }
  size_t size() const { return n_; }
  auto begin() const { return data_.begin(); }
  auto end() const { return begin() + n_; }
  T &operator[](size_t i) {
    ASTRA_ASSERT(i < n_);
    return data_[i];
  }
  T operator[](size_t i) const {
    ASTRA_ASSERT(i < n_);
    return data_[i];
  }
  T back() const { return (*this)[n_ - 1]; }
  bool operator==(const SmallVec &b) const {
    return std::equal(begin(), end(), b.begin(), b.end());
  }
  bool operator!=(const SmallVec &b) const { return !(*this == b); }
};
using Shape = SmallVec<int64_t, 4>;
using Strides = Shape;
inline Result<size_t> numel(const Shape &s) {
  size_t n = 1;
  if (!s.size())
    return Result<size_t>::err({Code::BadFormat, "rank zero"});
  for (auto d : s) {
    if (d <= 0 || n > SIZE_MAX / size_t(d))
      return Result<size_t>::err({Code::BadFormat, "invalid extent"});
    n *= d;
  }
  return Result<size_t>::ok(std::move(n));
}
inline Result<size_t> bytes(const Shape &s) {
  auto n = numel(s);
  if (!n.ok() || n.value() > SIZE_MAX / 4)
    return Result<size_t>::err({Code::BadFormat, "invalid tensor size"});
  return Result<size_t>::ok(n.value() * 4);
}
inline Strides contiguous(const Shape &s) {
  ASTRA_ASSERT(bytes(s).ok());
  auto st = s;
  int64_t step = 1;
  for (size_t i = s.size(); i-- > 0;) {
    st[i] = step;
    step *= s[i];
  }
  return st;
}
inline bool is_contiguous(const Shape &s, const Strides &st) {
  if (s.size() != st.size() || !bytes(s).ok())
    return false;
  auto expected = contiguous(s);
  for (size_t i = 0; i < s.size(); ++i)
    if (s[i] != 1 && expected[i] != st[i])
      return false;
  return true;
}
} // namespace astra
