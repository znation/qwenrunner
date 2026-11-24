#!/usr/bin/env bash
# build_llama.sh — the llama.cpp this branch serves with, built for this M1 Pro.
#
# Why not the Homebrew bottle or a release zip:
#   * the pinned commit knows `inkling2_loop` (the Homebrew v1.0.0 build, b12359,
#     does not), and
#   * this Mac has Command Line Tools but no Xcode, so `xcrun metal` is absent.
#     We therefore build with GGML_METAL_EMBED_LIBRARY=OFF: the .metal sources
#     are installed next to the binaries and compiled by Metal.framework at
#     startup (~5 s, once per process). That also makes kernel edits possible
#     without a metallib toolchain.
#
# The only source change is dropping the `ALL` from the `ggml-metal-lib` target:
# without Xcode, that target tries `xcrun metal` at build time and fails, and
# its default.metallib is not used by the runtime-source path anyway.
#
# Usage:  scripts/build_llama.sh
# Env:    LLAMA_DIR (default ~/opt/llama-cpp), LLAMA_COMMIT
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/opt/llama-cpp}"
LLAMA_COMMIT="${LLAMA_COMMIT:-4af4bb6d8ad83ec0b3ef84a3bc477ccfe179b4ff}" # 2026-11-24, inkling2_loop + dspark
JOBS="${JOBS:-$(sysctl -n hw.perflevel0.physicalcpu)}"

if [ ! -d "$LLAMA_DIR/.git" ]; then
  mkdir -p "$(dirname "$LLAMA_DIR")"
  git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"

git fetch --depth 1 origin "$LLAMA_COMMIT"
git checkout -q -f FETCH_HEAD

# Runtime-compiled kernels: the metallib target is not needed and cannot be
# built without Xcode. Idempotent if the line is already patched.
sed -i '' 's/ggml-metal-lib ALL/ggml-metal-lib/' ggml/src/ggml-metal/CMakeLists.txt

# M1 matvec tuning for the IQ2_XXS MoE path. Swept at d=4096, 64 tokens:
#   nr0/nsg   tg t/s
#   4/2       14.66   (upstream)
#   8/2       15.12
#   8/4       15.14-15.34  <- kept
#   16/2      15.03
#   4/4       14.67
# Prefill is unchanged (~82 t/s at 512 tokens + 4k depth).
sed -i '' -E 's/#define N_R0_IQ2_XXS [0-9]+/#define N_R0_IQ2_XXS 8/; s/#define N_SG_IQ2_XXS [0-9]+/#define N_SG_IQ2_XXS 4/' ggml/src/ggml-metal/ggml-metal-impl.h

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=OFF \
  -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j"$JOBS"

test -f build/bin/kernels/mul_mm.metal
test -x build/bin/llama-server
echo "built: $LLAMA_DIR/build/bin/llama-server ($(git rev-parse --short HEAD))"
echo "kernels: $LLAMA_DIR/build/bin/kernels (compiled at startup)"
