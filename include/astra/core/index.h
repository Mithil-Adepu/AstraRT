#pragma once
#include "shape.h"
namespace astra {
inline size_t offset(size_t flat, const Shape &s, const Strides &st) {
  size_t off = 0;
  for (size_t i = s.size(); i-- > 0;) {
    off += flat % s[i] * st[i];
    flat /= s[i];
  }
  return off;
}
} // namespace astra
