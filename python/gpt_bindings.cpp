#include "astra/gpt/decoder.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace astra;
using namespace astra::gpt;

static Decoder load(std::array<size_t, 6> config, py::object archive,
                    std::vector<size_t> buckets) {
  auto [version, t, d, h, l, v] = config;
  if (version != 2)
    throw py::value_error("unsupported GPT checkpoint");
  Weights w;
  for (auto item : archive) {
    auto key = py::cast<std::string>(item);
    if (key == "config")
      continue;
    auto a = archive[item].cast<py::array>();
    if (!a.dtype().is(py::dtype::of<float>()) ||
        !(a.flags() & py::array::c_style) || a.ndim() < 1 || a.ndim() > 2 ||
        !a.size())
      throw py::value_error("expected contiguous FP32: " + key);
    Shape shape;
    for (int i = 0; i < a.ndim(); i++)
      shape.push_back(a.shape(i));
    auto data = static_cast<const float *>(a.data());
    w.emplace(key, Parameter{shape, {data, data + a.size()}});
  }
  auto dec = Decoder::create({t, d, h, l, v}, std::move(w), std::move(buckets));
  if (!dec.ok())
    throw py::value_error(dec.status().msg);
  return dec.take();
}
PYBIND11_MODULE(_astra_gpt, m) {
  py::class_<Decoder>(m, "Decoder")
      .def_static("load", &load)
      .def("reset", &Decoder::reset)
      .def_property_readonly("capacity", &Decoder::capacity)
      .def_property_readonly("vocab", &Decoder::vocab)
      .def("stats",
           [](Decoder &d) {
             auto s = d.stats();
             py::dict r;
             r["position"] = s.position;
             r["bucket"] = s.bucket;
             r["plans"] = s.plans;
             r["kv_bytes"] = s.kv_bytes;
             r["workspace_bytes"] = s.workspace_bytes;
             return r;
           })
      .def(
          "prefill",
          [](Decoder &d, const std::vector<int> &ids, int pad) {
            py::array_t<float> out(d.vocab());
            auto s = d.prefill(ids, {out.mutable_data(), d.vocab()}, pad);
            if (!s.ok())
              throw py::value_error(s.msg);
            return out;
          },
          py::arg("ids"), py::arg("pad") = 0)
      .def("decode", [](Decoder &d, int id) {
        py::array_t<float> out(d.vocab());
        auto s = d.decode(id, {out.mutable_data(), d.vocab()});
        if (!s.ok())
          throw py::value_error(s.msg);
        return out;
      });
}
