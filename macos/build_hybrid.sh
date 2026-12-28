#!/bin/bash
# Build the offline, single-model GGUF worker from the same upstream tag as bundle_llama.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build
archive=build/llama-src.tar.gz
sha=4d9ab1727774ccee359d1c6907319f1ac1080c983ea74afe31bf9c0f44466d7e
if [[ ! -f "$archive" ]]; then
  curl -fsSL --retry 2 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13743 -o "$archive.part"
  mv "$archive.part" "$archive"
fi
echo "$sha  $archive" | shasum -a 256 -c -
src=build/llama.cpp-b13743
if [[ ! -e "$src/.edama-patched" || macos/hybrid/nemotron.patch -nt "$src/.edama-patched" ]]; then
  tar xzf "$archive" -C build
  patch -d "$src" -p1 < macos/hybrid/nemotron.patch
  echo 'include("${CMAKE_CURRENT_SOURCE_DIR}/../../../macos/hybrid/edama.cmake")' >> "$src/src/CMakeLists.txt"
  touch "$src/.edama-patched"
fi
export PATH="$ROOT/build/apple-tools/cmake/data/bin:$ROOT/build/apple-tools/bin:$ROOT/.venv/bin:$PATH"
cmake -G Ninja -S "$src" -B build/apple-llama -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.4 -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_NUMBER=13743 -DLLAMA_BUILD_COMMIT=7635c1fd4
cmake --build build/apple-llama --target llama-server --parallel 6
mkdir -p build/llama-stage
cp build/apple-llama/bin/llama-server build/llama-stage/llama-hybrid
