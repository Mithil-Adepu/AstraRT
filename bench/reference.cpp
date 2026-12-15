// Optional comparison adapters. Never linked into AstraRT or its wheel.
#include <Eigen/Core>
#include <llama.h>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
namespace py = pybind11;
using Array = py::array_t<float, py::array::c_style>;
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using View = Eigen::Map<const Matrix>;
Array linear(Array x, Array w) {
  if (x.ndim() != 2 || w.ndim() != 2 || x.shape(1) != w.shape(1))
    throw py::value_error("linear shape");
  auto m = x.shape(0), k = x.shape(1), n = w.shape(0);
  Array out({m, n});
  Eigen::Map<Matrix>(out.mutable_data(), m, n).noalias() =
      View(x.data(), m, k) * View(w.data(), n, k).transpose();
  return out;
}
class Llama {
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model{
      nullptr, llama_model_free};
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr,
                                                            llama_free};
  int vocab = 0;
  Array run(std::vector<llama_token> &ids) {
    if (ids.empty() || ids.size() > 64 ||
        std::any_of(ids.begin(), ids.end(),
                    [&](int t) { return t < 0 || t >= vocab; }))
      throw py::value_error("invalid tokens");
    if (llama_decode(ctx.get(),
                     llama_batch_get_one(ids.data(), int(ids.size()))) != 0)
      throw std::runtime_error("llama_decode failed");
    auto logits = llama_get_logits_ith(ctx.get(), -1);
    if (!logits)
      throw std::runtime_error("no logits");
    Array out(vocab);
    std::copy_n(logits, vocab, out.mutable_data());
    return out;
  }

public:
  explicit Llama(const std::string &path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    model.reset(llama_model_load_from_file(path.c_str(), mp));
    if (!model)
      throw std::runtime_error("could not load GGUF");
    vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx.reset(llama_init_from_model(model.get(), cp));
    if (!ctx)
      throw std::runtime_error("could not create context");
  }
  Array prefill(std::vector<llama_token> ids) {
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    return run(ids);
  }
  Array decode(llama_token id) {
    std::vector<llama_token> ids{id};
    return run(ids);
  }
};
PYBIND11_MODULE(_references, m) {
  llama_backend_init();
  m.def("linear", &linear);
  py::class_<Llama>(m, "Llama")
      .def(py::init<const std::string &>())
      .def("prefill", &Llama::prefill)
      .def("decode", &Llama::decode);
}
