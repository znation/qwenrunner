#!/usr/bin/env bash
# Build llama.cpp (pinned) with the CPU + Vulkan backends.
#
# glslc/libshaderc are NOT installed system-wide (no sudo on this box); they were
# fetched with `apt-get download` and extracted into tools/local/. Both the
# configure step (extension probes run glslc) and the build step (shader
# generation) need PATH/LD_LIBRARY_PATH pointing there.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="$ROOT/third_party/llama.cpp"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
PINNED_REV="33aeb17f85869279e3821f746bc645357139bc2c"
JOBS="${JOBS:-$(nproc)}"

export PATH="$ROOT/tools/local/usr/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT/tools/local/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export CMAKE_PREFIX_PATH="$ROOT/tools/local/usr:${CMAKE_PREFIX_PATH:-}"

if [ -d "$LLAMA_DIR/.git" ]; then
  have="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
  [ "$have" = "$PINNED_REV" ] || echo "WARNING: llama.cpp at $have, expected $PINNED_REV" >&2
fi

# Inkling-2-Mini Vulkan shader fusions (alphawavesolutions-io/inkling2-vulkan-opt,
# MIT; vendored in scripts/patches/): 10 fused shaders for the Inkling-specific
# ops (SSM_CONV_DECODE, DEPTH_MIX, CONTROL_DOWN/UP, REL_BIAS_MASK, SITU,
# TOPK_MOE, L2_CLIP, SIGMOID_MUL) - GPU dispatches per token 7145 -> 1881.
# Measured on this box's Vega (GCN5, gfx900), experts on CPU (-cmoe):
# decode 5.6 -> 7.3-7.6 t/s (+30%), prefill +4% (4.7k) / +15% (short),
# coherent output; upstream claims bit-exact short outputs.
#
# The patch targets b12628 (8a97fa98) EXACTLY and is applied only there.
# The pin has since moved to 33aeb17f (DSpark speculation, #32218) —
# upstream refactored the Inkling graph in between (block_stack, slice_2d,
# and a messages layout change the fused CONTROL shaders assume), so the
# 3-way apply conflicts in the 3 inkling2 model files and a naive
# resolution risks silent numeric breakage. Porting the fusion hooks to
# the new graph is pending; DSpark on the stock build measures faster
# than fusions without it anyway (RESULTS.md "Inkling 2 Mini: DSpark").
VKOPT_PATCH="$ROOT/scripts/patches/inkling2-vulkan-opt-b12628-combined.patch"
VKOPT_PIN="8a97fa98ab1a454709bbf5ac979661feaeadec40"
if [ -f "$VKOPT_PATCH" ] && [ "$(git -C "$LLAMA_DIR" rev-parse HEAD)" = "$VKOPT_PIN" ] \
   && git -C "$LLAMA_DIR" apply --check "$VKOPT_PATCH" 2>/dev/null; then
  git -C "$LLAMA_DIR" apply "$VKOPT_PATCH"
  echo "build: applied inkling2-vulkan-opt patch"
fi

# ggml-vulkan/CMakeLists.txt calls find_package(SPIRV-Headers CONFIG REQUIRED) but
# never links the imported target; upstream relies on SPIRV-Headers being installed
# system-wide (Debian: /usr/include/spirv/...). Ours lives under tools/local/, so add
# its include dir explicitly.
#
# GGML_CUDA=ON adds the NVIDIA backend for the Thunderbolt eGPU (GTX 1070, sm_61).
# CUDA 12.4 rejects gcc 14, so the host compiler is pinned to g++-13 — which
# nvidia-cuda-toolkit already depends on. Both backends live in one binary, so
# `-dev` picks the device.
CUDA="${GGML_CUDA:-OFF}"
CUDA_ARCH="${CUDA_ARCH:-61}"
CUDA_HOST_CC="${CUDA_HOST_CC:-/usr/bin/g++-13}"

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CXX_FLAGS="-isystem $ROOT/tools/local/usr/include"
  -DGGML_NATIVE=ON
  -DGGML_VULKAN=ON
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_SERVER=ON
  -DGGML_BACKEND_DL=OFF
  -DCMAKE_C_COMPILER=gcc
  -DCMAKE_CXX_COMPILER=g++
)
if [ "$CUDA" = "ON" ]; then
  CMAKE_ARGS+=(
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
    -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_CC"
  )
fi

cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" "${CMAKE_ARGS[@]}" \
  2>&1 | tee "$ROOT/logs/configure.log"

cmake --build "$BUILD_DIR" -j "$JOBS" 2>&1 | tee "$ROOT/logs/build.log"

echo "=== built binaries ==="
ls -la "$BUILD_DIR/bin/"
