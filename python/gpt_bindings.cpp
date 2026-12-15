#include "astra/gpt/paged.h"
#include "astra/gpt/server.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace astra;
using namespace astra::gpt;

static Precision parse_precision(const std::string &name) {
  if (name == "fp32")
    return Precision::FP32;
  if (name == "fp16")
    return Precision::FP16;
  if (name == "bf16")
    return Precision::BF16;
  if (name == "int8")
    return Precision::INT8;
  throw py::value_error("expected fp32, fp16, bf16 or int8");
}
static std::pair<Config, Weights> checkpoint(std::array<size_t, 6> config,
                                             py::object archive,
                                             const std::string &mode) {
  auto [version, t, d, h, l, v] = config;
  auto precision = parse_precision(mode);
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
  return {Config{t, d, h, l, v, precision}, std::move(w)};
}
static void check(const Status &s) {
  if (s.ok())
    return;
  if (s.code == Code::OOM) {
    PyErr_SetString(PyExc_MemoryError, s.msg.c_str());
    throw py::error_already_set();
  }
  throw py::value_error(s.msg);
}
static Decoder load(std::array<size_t, 6> config, py::object archive,
                    std::vector<size_t> buckets, const std::string &mode) {
  auto [cfg, w] = checkpoint(config, archive, mode);
  auto dec = Decoder::create(cfg, std::move(w), std::move(buckets));
  if (!dec.ok())
    throw py::value_error(dec.status().msg);
  return dec.take();
}
PYBIND11_MODULE(_astra_gpt, m) {
  py::class_<Ticket>(m, "Ticket").def("result", [](Ticket &ticket) {
    if (!ticket.valid())
      throw py::value_error("ticket already consumed");
    auto future = std::move(ticket);
    auto r = [&] {
      py::gil_scoped_release unlock;
      return future.get();
    }();
    check(r.status());
    return py::make_tuple(r.value().tokens, r.value().latency_ms);
  });
  py::class_<Server>(m, "Server")
      .def_static("load",
                  [](std::array<size_t, 6> config, py::object archive,
                     std::vector<size_t> buckets, size_t span, size_t count,
                     const std::string &mode, size_t batch, size_t limit) {
                    auto [cfg, w] = checkpoint(config, archive, mode);
                    auto d = PagedDecoder::create(
                        cfg, std::move(w), std::move(buckets), span, count);
                    check(d.status());
                    return std::make_unique<Server>(d.take(), batch, limit);
                  })
      .def("submit",
           [](Server &s, std::vector<int> prompt, size_t count) {
             auto t = s.submit(std::move(prompt), count);
             check(t.status());
             return t.take();
           })
      .def_property_readonly("peak_batch", &Server::peak_batch);
  m.def("projection_simd", &projection_simd);
  py::class_<PagedDecoder>(m, "PagedDecoder")
      .def_static("load",
                  [](std::array<size_t, 6> config, py::object archive,
                     std::vector<size_t> buckets, size_t span, size_t count,
                     const std::string &mode) {
                    auto [cfg, w] = checkpoint(config, archive, mode);
                    auto d = PagedDecoder::create(
                        cfg, std::move(w), std::move(buckets), span, count);
                    check(d.status());
                    return d.take();
                  })
      .def(
          "create",
          [](PagedDecoder &d, const std::vector<int> &prompt, int pad) {
            py::array_t<float> out(d.vocab());
            auto id = d.start(prompt, {out.mutable_data(), d.vocab()}, pad);
            check(id.status());
            return py::make_tuple(id.value(), out);
          },
          py::arg("prompt"), py::arg("pad") = 0)
      .def("append",
           [](PagedDecoder &d, SequenceId id, int token) {
             py::array_t<float> out(d.vocab());
             check(d.append(id, token, {out.mutable_data(), d.vocab()}));
             return out;
           })
      .def("fork",
           [](PagedDecoder &d, SequenceId id) {
             auto r = d.fork(id);
             check(r.status());
             return r.take();
           })
      .def("append_batch",
           [](PagedDecoder &d, const std::vector<SequenceId> &ids,
              const std::vector<int> &tokens) {
             if (ids.size() > d.capacity())
               throw py::value_error("batch exceeds workspace");
             py::array_t<float> out({ids.size(), d.vocab()});
             check(d.append_batch(ids, tokens,
                                  {out.mutable_data(), size_t(out.size())}));
             return out;
           })
      .def("free", [](PagedDecoder &d, SequenceId id) { check(d.release(id)); })
      .def("check", &PagedDecoder::consistent)
      .def("stats", [](PagedDecoder &d) {
        auto s = d.stats();
        auto &p = s.pool;
        py::dict r;
        r["blocks"] = p.blocks;
        r["block_tokens"] = p.block_tokens;
        r["free_blocks"] = p.free_blocks;
        r["active"] = p.active;
        r["tokens"] = p.tokens;
        r["tail_tokens"] = p.tail_tokens;
        r["kv_bytes"] = s.kv_bytes;
        r["projection_bytes"] = s.projection_bytes;
        r["workspace_bytes"] = s.workspace_bytes;
        return r;
      });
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
             r["projection_bytes"] = s.projection_bytes;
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
