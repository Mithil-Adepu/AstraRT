#pragma once
#include "tensor.h"
#include <map>
namespace astra {
enum class Op {
  Gemm,
  MatMul,
  Add,
  Relu,
  Gelu,
  Softmax,
  LayerNorm,
  Reshape,
  Transpose,
  Contiguous
}; // see section 0.5 R2
using Attr = std::variant<int64_t, double, bool, std::vector<int64_t>>;

enum class Act { None, Relu, Gelu };
struct Epilogue {
  int bias_id = -1;
  Act act = Act::None;
  int approx = 0;
}; // set by optimizer

struct Node {
  int id;
  Op op;
  std::vector<int> in, out;          // tensor ids
  std::map<std::string, Attr> attrs; // explicit, typed, NO defaults
  Epilogue epi;
};

} // namespace astra
