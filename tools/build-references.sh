#!/usr/bin/env bash
set -euo pipefail
# The adapter and external sources stay outside the runtime and wheel.
src=build/llama.cpp
out=build/llama
revision=a7a98e0fffed794396b3fbad4dcdbbc184963645
if [[ ! -d "$src" ]]; then
  git clone --depth 1 --branch b6500 https://github.com/ggml-org/llama.cpp.git "$src"
fi
if [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]]; then
  echo "Expected llama.cpp b6500 at $src" >&2
  exit 1
fi
CC=gcc CXX=g++ cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF
cmake --build "$out" --target llama -j "${JOBS:-2}"
eigen=$(python -c 'from importlib.metadata import distribution; print(distribution("cmeel-eigen").locate_file("cmeel.prefix/include/eigen3"))')
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
read -ra includes <<< "$(python -m pybind11 --includes)"
g++ -O3 -DNDEBUG -std=c++17 -shared -fPIC -fvisibility=hidden -mavx2 -mfma \
  -DEIGEN_DONT_PARALLELIZE "${includes[@]}" -I"$eigen" -I"$src/include" \
  -I"$src/ggml/include" bench/reference.cpp -L"$out/bin" -lllama \
  -Wl,-rpath,'$ORIGIN/../llama/bin' -o "build/release/_references$suffix"
