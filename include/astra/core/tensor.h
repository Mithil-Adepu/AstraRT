#pragma once
#include "dtype.h"
#include "shape.h"
#include "span.h"
namespace astra {
struct MemoryHandle {
  int32_t space;
  size_t offset;
};
struct TensorInfo {
  int id;
  std::string name;
  Shape shape;
  DType dt;
  Kind kind;
  size_t w_off = 0;
};
template <class P> struct TensorT {
  int id;
  P data;
  Shape shape;
  Strides strides;
  DType dt = DType::F32;
  template <class T> auto *as() const {
    return static_cast<
        std::conditional_t<std::is_same_v<P, const void *>, const T, T> *>(
        data);
  }
};
using TensorView = TensorT<const void *>;
using MutTensorView = TensorT<void *>;
} // namespace astra
