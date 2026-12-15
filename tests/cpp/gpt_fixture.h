#pragma once
#include "astra/gpt/decoder.h"
namespace astra::gpt {
inline Weights fixture_weights() {
  Weights w;
  auto add = [&](std::string key, Shape s) {
    w[key] = {s, std::vector<float>(numel(s).value(), 0.f)};
  };
  add("token.weight", {8, 4});
  add("position.weight", {5, 4});
  for (std::string n : {"final", "blocks.0.ln1", "blocks.0.ln2"}) {
    add(n + ".weight", {4});
    add(n + ".bias", {4});
  }
  add("blocks.0.qkv.weight", {4, 12});
  add("blocks.0.proj.weight", {4, 4});
  add("blocks.0.up.weight", {4, 16});
  add("blocks.0.down.weight", {16, 4});
  return w;
}
} // namespace astra::gpt
