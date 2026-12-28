#!/bin/bash
# Pin the official arm64 distribution. Reuse the verified archive for offline builds.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
archive="$ROOT/build/llama-b13743.tar.gz"
sha=fb427cec41ab9f33b0be11c321cf532b4e469b486a2db37fcaff3ae5c09f313d
if [[ ! -f "$archive" ]]; then
  curl --fail --location --retry 2 https://github.com/ggml-org/llama.cpp/releases/download/b13743/llama-b13743-bin-macos-arm64.tar.gz -o "$archive.part"
  mv "$archive.part" "$archive"
fi
echo "$sha  $archive" | shasum -a 256 -c -
mkdir -p "$1"
tar -xzf "$archive" --strip-components=1 -C "$1" 'llama-b13743/llama-server' 'llama-b13743/LICENSE' \
  'llama-b13743/libggml*.dylib' 'llama-b13743/libllama.*dylib' 'llama-b13743/libllama-common*.dylib' \
  'llama-b13743/libllama-server-impl.dylib' 'llama-b13743/libmtmd*.dylib'
"$1/llama-server" --version
