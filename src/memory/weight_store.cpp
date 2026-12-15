#include "astra/memory/weight_store.h"
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
namespace astra {
Result<WeightStore> WeightStore::load(const std::string &path, const Graph &g) {
  using R = Result<WeightStore>;
  auto bad = []() { return R::err({Code::BadFormat, "invalid weight file"}); };
  try {
    auto status = g.validate();
    if (!status.ok())
      return R::err(status);
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
      return bad();
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 20) {
      close(fd);
      return bad();
    }
    size_t len = st.st_size;
    auto ptr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED)
      return bad();
    WeightStore w;
    w.mapping = {ptr, Unmap{len}};
    auto p = static_cast<const unsigned char *>(ptr);
    auto word = [&](size_t off) {
      uint32_t v;
      memcpy(&v, p + off, 4);
      return v;
    };
    auto wide = [&](size_t off) {
      uint64_t v;
      memcpy(&v, p + off, 8);
      return v;
    };
    if (memcmp(p, "ASTW", 4) || word(8) != 0x01020304 || word(12) != 1)
      return bad();
    if (word(4) != 1)
      return R::err({Code::BadVersion, "weights version"});
    size_t count = word(16);
    if (count > (len - 20) / 24 || count > g.tensors.size())
      return bad();
    w.raw_.resize(g.tensors.size());
    size_t end = 20 + 24 * count;
    for (size_t i = 0; i < count; ++i) {
      auto base = 20 + 24 * i;
      size_t id = word(base), off = wide(base + 4), n = wide(base + 12);
      if (id >= w.raw_.size() || w.raw_[id] || off % 64 || off < end ||
          off > len || n > len - off)
        return bad();
      auto &t = g.tensors[id];
      if (t.kind != Kind::Weight || t.w_off != off ||
          bytes(t.shape).value() != n)
        return bad();
      if (crc32_z(0, p + off, n) != word(base + 20))
        return R::err({Code::BadCrc, "weight CRC"});
      w.raw_[id] = p + off;
      end = off + n;
    }
    for (auto &t : g.tensors)
      if (t.kind == Kind::Weight && !w.raw_[t.id])
        return bad();
    return R::ok(std::move(w));
  } catch (const std::bad_alloc &) {
    return R::err({Code::OOM, "weights"});
  } catch (const std::exception &e) {
    return R::err({Code::BadFormat, e.what()});
  }
}
} // namespace astra
