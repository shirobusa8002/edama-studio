#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${EDAMA_BUILD_PYTHON:-$ROOT/.venv/bin/python}"
OUTPUT="${EDAMA_APP_OUTPUT:-$ROOT/dist/Edama Studio.app}"

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "Build this application on an Apple Silicon Mac." >&2
  exit 1
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Output already exists: $OUTPUT. Move it aside or set EDAMA_APP_OUTPUT." >&2
  exit 1
fi
"$PYTHON" -c 'import PyInstaller, coremltools, torch' >/dev/null
mkdir -p "$ROOT/build" "$(dirname "$OUTPUT")"
STAGE="$(mktemp -d "$ROOT/build/edama-macos.XXXXXX")"
cleanup() { "$PYTHON" -c 'import shutil,sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$STAGE"; }
trap cleanup EXIT

bash "$ROOT/macos/build_hybrid.sh"
export EDAMA_MACOS_KERNEL="$STAGE/edama_cpu_moe_macos_arm64.dylib"
export PYINSTALLER_CONFIG_DIR="$STAGE/pyinstaller-cache"
clang++ -O3 -std=c++17 -shared -fPIC -pthread \
  "$ROOT/src/edama_studio/csrc/edama_cpu_moe.cpp" -o "$EDAMA_MACOS_KERNEL"
"$PYTHON" -m PyInstaller --noconfirm --workpath "$STAGE/build" --distpath "$STAGE/dist" "$ROOT/macos/engine.spec"

APP="$STAGE/Edama Studio.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/engine" "$STAGE/AppIcon.iconset"
swiftc -parse-as-library -target arm64-apple-macosx14.4 -O "$ROOT/macos/EdamaApp.swift" -o "$APP/Contents/MacOS/Edama Studio"
cp "$ROOT/macos/Info.plist" "$APP/Contents/Info.plist"
ditto "$STAGE/dist/edama-engine" "$APP/Contents/Resources/engine/edama-engine"
swift "$ROOT/macos/make_icon.swift" "$STAGE/icon.png"
for SIZE in 16 32 128 256 512; do
  sips -z "$SIZE" "$SIZE" "$STAGE/icon.png" --out "$STAGE/AppIcon.iconset/icon_${SIZE}x${SIZE}.png" >/dev/null
  DOUBLE=$((SIZE * 2))
  sips -z "$DOUBLE" "$DOUBLE" "$STAGE/icon.png" --out "$STAGE/AppIcon.iconset/icon_${SIZE}x${SIZE}@2x.png" >/dev/null
done
iconutil -c icns "$STAGE/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"
bash "$ROOT/macos/bundle_llama.sh" "$APP/Contents/Resources/llama"
cp "$ROOT/build/llama-stage/llama-hybrid" "$APP/Contents/Resources/llama/"
cp "$ROOT/build/llama.cpp-b13743/gguf-py/LICENSE" "$APP/Contents/Resources/llama/LICENSE-gguf-py"
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"
ditto "$APP" "$OUTPUT"
echo "Built: $OUTPUT"
