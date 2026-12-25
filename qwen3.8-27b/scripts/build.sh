#!/usr/bin/env bash
# Build llama.cpp (pinned) for Apple Silicon: Metal GPU backend + CPU backend
# (NEON/dotprod, Accelerate BLAS).
#
# Needs only the Xcode Command Line Tools and cmake (`brew install cmake`). The
# Metal shader library is compiled at build time and embedded in the binary
# (GGML_METAL_EMBED_LIBRARY), so the build directory is relocatable and nothing
# is read from disk at startup.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="$ROOT/third_party/llama.cpp"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
PINNED_REV="aa5e0092fdb8980b9e89498dfb73049b4fe204c2"
# Performance cores only: the two efficiency cores make a parallel compile
# slower to finish, not faster, and the build competes with nothing else.
JOBS="${JOBS:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "build.sh: this tree is tuned for Apple Silicon macOS (Metal);" \
       "found $(uname -s)/$(uname -m)." >&2
  exit 1
fi

if [ -d "$LLAMA_DIR/.git" ]; then
  have="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
  [ "$have" = "$PINNED_REV" ] || echo "WARNING: llama.cpp at $have, expected $PINNED_REV" >&2
fi

# GGML_NATIVE=ON picks up the M1's armv8.4-a + dotprod (no i8mm on M1).
# GGML_BACKEND_DL=OFF keeps Metal and CPU in the one binary, as before.
CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_NATIVE=ON
  -DGGML_METAL=ON
  -DGGML_METAL_EMBED_LIBRARY=ON
  -DGGML_ACCELERATE=ON
  -DGGML_BLAS=ON
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_SERVER=ON
  -DGGML_BACKEND_DL=OFF
)

mkdir -p "$ROOT/logs"
cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" "${CMAKE_ARGS[@]}" \
  2>&1 | tee "$ROOT/logs/configure.log"

cmake --build "$BUILD_DIR" -j "$JOBS" 2>&1 | tee "$ROOT/logs/build.log"

echo "=== built binaries ==="
ls -la "$BUILD_DIR/bin/"
