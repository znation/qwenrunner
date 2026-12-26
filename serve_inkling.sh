#!/usr/bin/env bash
# serve_inkling.sh — Inkling 2 Mini on this machine: M1 Pro, 16 GB unified memory.
#
# The branch default until 2026-12-25; serve.sh now runs Qwen4-35B-A3B at 128k.
# OpenAI-compatible on $PORT (8090), llama.cpp (Metal).
# REQUIRED: every slot is at least 64k context. The default is the fastest
# measured total throughput under the tumwater replay: 2 slots x 64k, q8_0 KV.
# (A 3-slot q4_0 config benches faster at 4k depth but starves at 36k depth.)
#
# Why this engine: measured on this machine (RESULTS.md, "M1 Pro 16 GB").
# llama.cpp is the only tested engine that serves Inkling 2 Mini over HTTP
# with three 64k slots. Ersinky's four-lane server is faster per watt but caps
# each lane at 16k and is therefore NOT a tumwater config. Its single-stream
# 64k path is faster than llama.cpp's (16.9 vs 14.1 t/s), but has no parallel
# 64k server. LAMQ OOMs at 8k; Splash/mlx-serve cannot load this model.
#
# Shapes measured at >=64k/slot. The first two rows are the tumwater replay
# (36k-token median prompts, 12 warm + 4 scored turns):
#
#   slots x ctx  kv  sessions  agg out   stream p50  TTFT p50  turns/min  peak
#   2 x 64k      q8      2      4.00 t/s   7.54 t/s    46.4 s    2.21      14.2 GiB <- default
#   3 x 64k      q4      3      3.44 t/s   1.96 t/s    35.9 s    2.12      15.1 GiB
#
# Shallow warm 4k depth, for reference:
#   2 x 64k q8 ub64: 19.4 t/s aggregate; 3 x 64k q4 ub128: 22.7-23.3 t/s.
#   Four 64k slots OOM; three q8 slots OOM; two q8 slots at ub128 OOM.
#
# Default: 2 x 64k, q8 KV, ub 64. It wins the replay on total output t/s,
# per-stream decode, turns/min, and peak memory. The 3x64 q4 config has more
# slots but loses ~4x per-stream decode at depth because the three caches
# leave no memory headroom.
#
# Why the other flags:
#   * IQ2_XXS is 7.89 GiB. Q2_K_XL is 8.50 GiB with better KLD/top-1 (Unsloth
#     table). At 2x64k it needs KV=q4_0 UB=128; with q8 KV it starts but OOMs
#     on two concurrent 4k prefills. QUALITY=1 selects it.
#   * 64k slots need -ub 64 (q8 KV). ub128 fails to allocate the graph
#     compute buffer; KV q4 halves the cache and lets ub128 fit.
#   * -cram 0 + --no-cache-idle-slots: on 16 GB the 8 GiB default prompt
#     cache competes with the weights. Idle slots keep their KV in place
#     instead of being snapshotted to RAM and dropped.
#   * -ctxcp 1: one checkpoint per slot; the default 32 multiplies SWA state.
#
# Env:
#   MODEL     weights (default IQ2_XXS below)
#   NP        slots (default 2)
#   CTX       context per slot (default 65536; must be >= MIN_CTX). Total is NP*CTX.
#   MIN_CTX   minimum context per slot (default 65536; refuses smaller configs)
#   UB        physical ubatch (default 64; q8 at 64k needs 64)
#   KV        KV cache type (default q8_0; q4_0 only for the 3-slot experiment)
#   NCMOE     expert layers kept on CPU (default 0; 4 lets q8+ub128 start,
#             but costs ~40% aggregate on this shape)
#   QUALITY=1 Q2_K_XL weights (at 2x64k use KV=q4_0 UB=128)
#   CACHE_RAM prompt-cache MiB (default 0)
#   CTXCP PORT HOST ALIAS LOG_DIR THREADS
#   LLAMA_DIR / LLAMA_BIN   the source build (scripts/build_llama.sh)
#
#   ./serve_inkling.sh                       # 2 x 64k, q8 KV, :8090 (default)
#   NP=3 KV=q4_0 UB=128 ./serve_inkling.sh   # 3 x 64k, more slots, slower at depth
#   NP=1 KV=q8_0 UB=64 ./serve_inkling.sh    # 1 x 64k, 14.1 t/s single stream
#   CTX=32768 ./serve_inkling.sh             # refused: below the 64k tumwater minimum
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ENGINE:-llama}" = "erisinky" ]; then
  echo "serve: erisinky quad is 16k per lane and is not a tumwater config" >&2
  echo "serve: use scripts/serve_quad.sh only for experiments (ALLOW_SUB64K=1)" >&2
  exit 2
fi
LLAMA_DIR="${LLAMA_DIR:-$HOME/opt/llama-cpp}"
BIN="${LLAMA_BIN:-$LLAMA_DIR/build/bin/llama-server}"

MODEL="${MODEL:-$HOME/opt/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf}"
NP="${NP:-2}"
CTX="${CTX:-65536}"
MIN_CTX="${MIN_CTX:-65536}"
UB="${UB:-64}"
KV="${KV:-q8_0}"
NCMOE="${NCMOE:-0}"
CACHE_RAM="${CACHE_RAM:-0}"
if [ "$CTX" -lt "$MIN_CTX" ] && [ "${ALLOW_SUB64K:-0}" != "1" ]; then
  echo "serve: context $CTX is below the $MIN_CTX minimum required for tumwater" >&2
  echo "serve: set ALLOW_SUB64K=1 only for non-tumwater experiments" >&2
  exit 2
fi
if [ "${QUALITY:-0}" = "1" ]; then
  MODEL="${MODEL_QUALITY:-$HOME/opt/inkling/Inkling-2-Mini-UD-Q2_K_XL.gguf}"
fi

PORT="${PORT:-8090}"
HOST="${HOST:-127.0.0.1}"
ALIAS="${ALIAS:-Inkling-2-Mini}"
THREADS="${THREADS:-6}"
CTXCP="${CTXCP:-1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/llama.$PORT.log"

if [ ! -x "$BIN" ]; then
  echo "serve: llama-server not found at $BIN" >&2
  echo "serve: build it once with scripts/build_llama.sh (Homebrew v1.0.0 is too old:" >&2
  echo "serve: it does not know the inkling2_loop architecture)" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "serve: weights not found at $MODEL" >&2
  echo "serve: see README, 'Install'" >&2
  exit 1
fi

# This build compiles its Metal kernels from source at startup because the
# machine has no Xcode Metal toolchain. Point it at build/bin/kernels.
export GGML_METAL_PATH_RESOURCES="$(cd "$(dirname "$BIN")" && pwd)"

TOTAL_CTX=$((NP * CTX))
ARGS=(-m "$MODEL"
      -c "$TOTAL_CTX" -np "$NP" -ub "$UB" -b 2048
      -ngl 999 -fa on -ctk "$KV" -ctv "$KV"
      -t "$THREADS"
      -cram "$CACHE_RAM" -ctxcp "$CTXCP"
      --host "$HOST" --port "$PORT"
      --no-webui --metrics
      --alias "$ALIAS" --jinja)
if [ "$NCMOE" -gt 0 ]; then ARGS+=(-ncmoe "$NCMOE"); fi
if [ "$CACHE_RAM" -eq 0 ]; then ARGS+=(--no-cache-idle-slots); fi

echo "serve: llama.cpp $(basename "$MODEL") slots=$NP ctx/slot=$CTX ub=$UB kv=$KV ncmoe=$NCMOE"
echo "serve: http://$HOST:$PORT/v1  model id: $ALIAS  log: $LOG"
exec "$BIN" "${ARGS[@]}" "$@" > >(tee -a "$LOG") 2>&1
