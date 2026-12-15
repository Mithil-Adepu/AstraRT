#pragma once
#include "assert.h"
#include <array>
#include <type_traits>
#include <vector>
namespace astra {
template <class T> struct Span {
  T *p = nullptr;
  size_t n = 0;
  Span() = default;
  Span(T *ptr, size_t len) : p(ptr), n(len) { ASTRA_ASSERT(ptr || !len); }
  template <size_t N> Span(T (&a)[N]) : Span(a, N) {}
  template <class C, class = std::enable_if_t<std::is_convertible_v<
                         decltype(std::declval<C &>().data()), T *>>>
  Span(C &a) : Span(a.data(), a.size()) {}
  size_t size() const { return n; }
  T &operator[](size_t i) const {
    ASTRA_ASSERT(i < n);
    return p[i];
  }
  T *begin() const { return p; }
  T *end() const { return p + n; }
  Span subspan(size_t i, size_t count) const {
    ASTRA_ASSERT(i <= n && count <= n - i);
    return {p + i, count};
  }
};
} // namespace astra
