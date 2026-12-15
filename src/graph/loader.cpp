#include "astra/graph/graph.h"
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace astra {
using Json = nlohmann::json;
static int64_t integer(const Json &j) {
  if (!j.is_number_integer() ||
      (j.is_number_unsigned() && j.get<uint64_t>() > INT64_MAX))
    throw std::invalid_argument("integer required");
  return j.get<int64_t>();
}
static int id(const Json &j) {
  auto v = integer(j);
  if (v < 0 || v > INT32_MAX)
    throw std::invalid_argument("invalid id");
  return int(v);
}
static std::vector<int> ids(const Json &j) {
  if (!j.is_array())
    throw std::invalid_argument("expected list");
  std::vector<int> v;
  for (auto &i : j)
    v.push_back(id(i));
  return v;
}
Result<Graph> load_graph(const std::string &path) {
  using R = Result<Graph>;
  try {
    std::ifstream file(path);
    auto j = Json::parse(file);
    Graph g{};
    if (integer(j.at("version")) != 1)
      return R::err({Code::BadVersion, "graph version"});
    g.version = 1;
    g.inputs = ids(j.at("inputs"));
    g.outputs = ids(j.at("outputs"));
    const std::map<std::string, Kind> kinds{{"input", Kind::Input},
                                            {"output", Kind::Output},
                                            {"activation", Kind::Activation},
                                            {"weight", Kind::Weight}};
    const std::map<std::string, Op> ops{{"Gemm", Op::Gemm},
                                        {"Add", Op::Add},
                                        {"Relu", Op::Relu},
                                        {"Reshape", Op::Reshape},
                                        {"Contiguous", Op::Contiguous},
                                        {"Transpose", Op::Transpose},
                                        {"MatMul", Op::MatMul},
                                        {"Gelu", Op::Gelu},
                                        {"Softmax", Op::Softmax},
                                        {"LayerNorm", Op::LayerNorm}};
    if (!j.at("tensors").is_array() || !j.at("nodes").is_array())
      throw std::invalid_argument("graph lists");
    for (auto &t : j.at("tensors")) {
      if (t.at("dtype") != "f32" || !t.at("shape").is_array() ||
          t.at("shape").size() > 4)
        throw std::invalid_argument("dtype or rank");
      TensorInfo info{id(t.at("id")),
                      t.at("name").get<std::string>(),
                      {},
                      DType::F32,
                      kinds.at(t.at("kind").get<std::string>())};
      for (auto &d : t.at("shape"))
        info.shape.push_back(integer(d));
      if (info.kind == Kind::Weight)
        info.w_off = integer(t.at("w_off"));
      g.tensors.push_back(std::move(info));
    }
    for (auto &v : j.at("nodes")) {
      auto op = v.at("op").get<std::string>();
      if (!ops.count(op))
        return R::err({Code::UnsupportedOp, op});
      Node n{id(v.at("id")),   ops.at(op), ids(v.at("in")),
             ids(v.at("out")), {},         {}};
      if (!v.at("attrs").is_object())
        throw std::invalid_argument("attrs");
      for (auto &[key, val] : v.at("attrs").items()) {
        if (val.is_boolean())
          n.attrs[key] = val.get<bool>();
        else if (val.is_number_float())
          n.attrs[key] = val.get<double>();
        else if (val.is_array()) {
          std::vector<int64_t> list;
          for (auto &x : val)
            list.push_back(integer(x));
          n.attrs[key] = std::move(list);
        } else
          n.attrs[key] = integer(val);
      }
      g.nodes.push_back(std::move(n));
    }
    auto s = infer_shapes(g);
    if (!s.ok())
      return R::err(s);
    return R::ok(std::move(g));
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "graph"});
  } catch (const std::exception &e) {
    return R::err({Code::BadFormat, e.what()});
  }
}
} // namespace astra
