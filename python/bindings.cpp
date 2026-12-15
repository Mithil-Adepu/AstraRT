#include "astra/backend/cpu_backend.h"
#include "astra/emulation/chain.h"
#include "astra/graph/optimizer.h"
#include "astra/ops/gemm.h"
#include "astra/runtime/executor.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace astra;
template <class T> T checked(Result<T> r) {
  if (!r.ok())
    throw py::value_error(r.status().msg);
  return r.take();
}
using Array = py::array_t<float, py::array::c_style>;
PYBIND11_MODULE(_astrart, m) {
  using emulation::Chain;
  py::class_<Chain>(m, "EmulatedChain")
      .def(py::init<const std::string &, double, int>(), py::arg("path"),
           py::arg("gb_s"), py::arg("device_threads"))
      .def_property_readonly("upload_bytes", &Chain::upload_bytes)
      .def_property_readonly(
          "shapes",
          [](const Chain &c) {
            auto &g = c.graph();
            std::vector<std::array<int64_t, 3>> shapes;
            for (auto &n : g.nodes) {
              auto &x = g.tensors[n.in[0]].shape;
              shapes.push_back({x[0], x[1], g.tensors[n.out[0]].shape[1]});
            }
            return shapes;
          })
      .def(
          "run",
          [](Chain &c, Array x, const std::string &mask) {
            auto &g = c.graph();
            auto &input = g.tensors[g.inputs[0]].shape;
            if (x.ndim() != 2 || x.shape(0) != input[0] ||
                x.shape(1) != input[1])
              throw py::value_error("expected exported input shape");
            auto &output = g.tensors[g.outputs[0]].shape;
            Array y({output[0], output[1]});
            auto status = c.run({x.data(), size_t(x.size())},
                                {y.mutable_data(), size_t(y.size())}, mask);
            if (!status.ok())
              throw py::value_error(status.msg);
            auto &s = c.metrics();
            py::dict stats;
            stats["elapsed_ns"] = s.elapsed_ns;
            stats["transfer_ns"] = s.transfer_ns;
            stats["bytes"] = s.payload;
            stats["copies"] = s.copies;
            stats["node_ns"] = s.node_ns;
            return py::make_tuple(y, stats);
          },
          py::arg("x").noconvert(), py::arg("mask"));
  m.def("_gemm", [](Array a, Array b, int version, bool trans) {
    if (version < 1 || version > 6 || a.ndim() != 2 || b.ndim() != 2 ||
        !a.size() || !b.size() || a.shape(1) != b.shape(trans ? 1 : 0))
      throw py::value_error("invalid GEMM");
    Array c({a.shape(0), b.shape(trans ? 0 : 1)});
    Gemm g{a.data(),
           b.data(),
           c.mutable_data(),
           size_t(a.shape(0)),
           size_t(c.shape(1)),
           size_t(a.shape(1)),
           trans};
    g.threads = 2;
    gemm(g, version);
    return c;
  });
  m.def("cpu_budget", &cpu_budget);
  m.def("gemm_row_tile", [] { return avx2() ? 64 : 48; });
  py::class_<Executor>(m, "Runtime")
      .def_static(
          "load",
          [](std::string path, int threads, bool fuse, bool prepack,
             bool profile, bool capture, size_t inter_op) {
            auto g = checked(load_graph(path + "/graph.json"));
            auto w = checked(WeightStore::load(path + "/weights.bin", g));
            auto s = optimize(g, w, fuse);
            if (!s.ok())
              throw py::value_error(s.msg);
            return checked(Executor::create(
                std::move(g), std::move(w), {}, std::make_unique<CpuBackend>(),
                {threads, false, profile, prepack, capture, inter_op}));
          },
          py::arg("path"), py::arg("threads") = 1, py::arg("fuse") = false,
          py::arg("prepack") = false, py::arg("profile") = false,
          py::arg("capture") = false, py::arg("inter_op") = 1)
      .def("trace",
           [](Executor &e, const std::string &path) {
             auto s = dump_chrome_trace(e.events, path);
             if (!s.ok())
               throw py::value_error(s.msg);
           })
      .def("activations",
           [](Executor &e) {
             py::dict values;
             for (auto &node : e.graph().nodes) {
               if (e.snapshots.empty())
                 throw py::value_error("capture disabled");
               auto &t = e.graph().tensors[node.out[0]];
               Array data(
                   std::vector<py::ssize_t>(t.shape.begin(), t.shape.end()));
               auto &v = e.snapshots[node.id];
               std::copy(v.begin(), v.end(), data.mutable_data());
               values[py::str(t.name)] = data;
             }
             return values;
           })
      .def("stats",
           [](Executor &e) {
             auto &p = e.plan();
             py::dict d;
             d["pack_us"] = e.pack_us;
             d["nodes"] = e.graph().nodes.size();
             d["arena"] = p.arena_bytes;
             d["activation"] = p.activation_bytes;
             d["scratch"] = p.scratch_bytes;
             d["raw"] = p.lb_raw;
             d["aligned"] = p.lb_aligned;
             return d;
           })
      .def("run", [](Executor &e, std::vector<Array> xs) {
        auto &g = e.graph();
        if (xs.size() != g.inputs.size())
          throw py::value_error("input count");
        std::vector<TensorView> in;
        std::vector<MutTensorView> out;
        std::vector<Array> result;
        for (size_t i = 0; i < xs.size(); i++) {
          auto &t = g.tensors[g.inputs[i]];
          if (!std::equal(t.shape.begin(), t.shape.end(), xs[i].shape(),
                          xs[i].shape() + xs[i].ndim()))
            throw py::value_error("shape mismatch");
          in.push_back({t.id, xs[i].data(), t.shape, contiguous(t.shape)});
        }
        for (int id : g.outputs) {
          auto &s = g.tensors[id].shape;
          result.emplace_back(std::vector<py::ssize_t>(s.begin(), s.end()));
          out.push_back({id, result.back().mutable_data(), s, contiguous(s)});
        }
        auto status = e.run(in, out);
        if (!status.ok())
          throw py::value_error(status.msg);
        return result;
      });
}
