#!/usr/bin/env bash
# serve.sh — Inkling 2 Mini on this machine: M1 Pro, 16 GB unified memory.
#
# One entry point. OpenAI-compatible on $PORT (8090), llama.cpp (Metal),
# two slots at 64k context each.
#
# Why this engine: measured on this machine (RESULTS.md, "M1 Pro 16 GB").
# llama.cpp is the only tested engine that serves Inkling 2 Mini over HTTP
# with a 64k prompt and more than one slot. The erisinky `quad` path is faster
# in a batch benchmark (31.8 vs 25.4 t/s aggregate at four 16k contexts) and
# has its own continuous four-lane OpenAI server: ENGINE=erisinky ./serve.sh.
# LAMQ (MLX) is faster on a near-empty prompt but OOMs at 8k and serves one
# request at a time; Splash, mlx-serve and the 27B/Flash-Next arms from the M5
# Max branch cannot load this model or fit 16 GB.
#
# Shapes measured at 64k/slot (q8_0 KV unless noted, ubatch as shown):
#
#   slots x ctx   ub    kv     agg decode   per stream   cold 4k TTFT   cached
#   1 x 64k      128    q8     14.1 t/s     14.1 t/s     67 s            0.34 s   <- default
#   2 x 64k       64    q8     19.4 t/s     9.6 t/s      165 s           1.03 s
#   2 x 64k      128    q4     18.7 t/s     9.3 t/s      136 s           0.54 s
#   2 x 64k      128    q4*    18.4 t/s     9.1 t/s      146 s           0.60 s   (* Q2_K_XL weights)
#   2 x 64k      128    q8      OOM (graph compute buffer + KV)
#   2 x 64k      128    q8*    11.2 t/s     5.5 t/s      355 s           1.04 s   (* -ncmoe 4)
#   4 x 16k      512    q8     25.4 t/s     6.3 t/s      153-243 s (4 at once) 1.25 s
#
# Default: 1 x 64k, q8 KV, ub 128. One stream is 14.1 t/s end to end; two
# streams share the GPU and each drops to 9.6 while aggregate rises to 19.4.
# Use NP=2 when aggregate throughput matters; use NP=1 for the fastest single
# stream. q4 KV prefills faster (2 x 64k only); FLEET=1 gives 4 x 16k.
#
# The other fast engines do not satisfy this 64k server shape: Strata SQ-10
# reaches 19.9 t/s but clamps context to 12,288 (q4 KV, one slot); erisinky
# m1-latest is correct and does 31.8 t/s aggregate as a four-stream batch, with
# a 16k-per-lane OpenAI server. See RESULTS.md, "Quad: four lanes".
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
#   NP        slots (default 1)
#   CTX       context per slot (default 65536). Total is NP*CTX.
#   UB        physical ubatch (default 128 for 1 slot; 2 slots at 64k need 64)
#   KV        KV cache type (default q8_0; q4_0 fits ub128 at 64k)
#   NCMOE     expert layers kept on CPU (default 0; 4 lets q8+ub128 start,
#             but costs ~40% aggregate on this shape)
#   FLEET=1   4 x 16k, ub 512, cache-ram 1024 (the high-throughput shape)
#   QUALITY=1 Q2_K_XL weights (at 2x64k use KV=q4_0 UB=128)
#   CACHE_RAM prompt-cache MiB (default 0; FLEET uses 1024)
#   CTXCP PORT HOST ALIAS LOG_DIR THREADS
#   LLAMA_DIR / LLAMA_BIN   the source build (scripts/build_llama.sh)
#
#   ./serve.sh                       # 2 x 64k, q8 KV, :8090
#   KV=q4_0 ./serve.sh               # 2 x 64k, faster cold prefill
#   NP=1 ./serve.sh                  # 1 x 64k
#   FLEET=1 ./serve.sh               # 4 x 16k, max aggregate
#   ENGINE=erisinky ./serve.sh       # four-lane erisinky OpenAI server (16k/lane)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${ENGINE:-llama}" = "erisinky" ]; then
  exec "$ROOT/scripts/serve_quad.sh" "$@"
fi
LLAMA_DIR="${LLAMA_DIR:-$HOME/opt/llama-cpp}"
BIN="${LLAMA_BIN:-$LLAMA_DIR/build/bin/llama-server}"

MODEL="${MODEL:-$HOME/opt/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf}"
NP="${NP:-1}"
CTX="${CTX:-65536}"
UB="${UB:-128}"
KV="${KV:-q8_0}"
NCMOE="${NCMOE:-0}"
CACHE_RAM="${CACHE_RAM:-0}"
if [ "${FLEET:-0}" = "1" ]; then
  NP="${NP_FLEET:-4}"
  CTX="${CTX_FLEET:-16384}"
  UB="${UB_FLEET:-512}"
  CACHE_RAM="${CACHE_RAM_FLEET:-1024}"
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
