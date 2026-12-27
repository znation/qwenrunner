#!/usr/bin/env bash
# serve.sh — Qwen4-35B-A3B with 128k context on this machine: M1 Pro, 16 GB
# unified memory. OpenAI-compatible on $PORT (8090), llama.cpp (Metal), run
# under scripts/mac_guard.py, which kills the server before the Mac freezes.
# The previous default, Inkling 2 Mini at 2 x 64k, is ./serve_inkling.sh.
#
# Measured 2026-12-25 on AC power with Low Power Mode OFF, one conversation
# grown in five parts with a number hidden in each (RESULTS.md):
#
#   CTX   KV cache       NCMOE  result (prefill / decode)
#   128k  q8_0, SSD file     4  reaches 127k, but 35 / 0.17 t/s there
#   128k  q4_0, Metal        4  ~200 / 26 t/s; killed at ~98k (wired > 13312 MiB)
#   128k  q4_0, Metal       12  107-130 / 15-24 t/s; killed at ~64k (same limit)
#   128k  q4_0, Metal       16  passes: 127k, 5/5 recalled, 52-185 / 13-23 t/s <- default
#   256k  q4_0, Metal       20  passes: 258k, 5/5 recalled, 42-85 / 11-16 t/s
#
# Why these flags:
#   * -ncmoe 16 keeps 16 of 40 layers' experts out of Metal, so the server
#     holds ~8 GiB there. macOS's own wired memory swung between 1.7 and 4.6 GiB
#     during the 128k tests, and that, not the server, caused both kills above.
#     The price is prefill speed: those experts are read from the SSD when
#     they are not in the file cache. Expect 60-120 t/s after a fresh start.
#     256k doubles the KV cache, so it needs NCMOE=20.
#   * -ctk/-ctv q4_0 on Metal. q8_0 needs ~0.8 GiB more and is untested
#     at depth with NCMOE=16. In an SSD file (--kv-offload-dir) it thrashes at depth.
#   * -lzm on and -ot per_layer_token_embd=CPU leave the 11.5 GB n-gram table
#     (the second GGUF) on the SSD. -fit off, because --fit counts that table
#     as resident memory.
#   * -np 1: one conversation at a time. A request from another conversation
#     takes the slot, and the first one is then read again from the start.
#     NP=2 gives two slots sharing the one 128k pool (-kvu), with -sps 0.5:
#     at the default 0.1, a short side request matches the long conversation's
#     slot on template text alone and evicts it.
#
# Env:
#   MODEL       first GGUF of the pair (default under models/, see README)
#   CTX         total context (default 131072), shared by all slots
#   NP NCMOE KV UB THREADS CTXCP
#   PORT HOST ALIAS LOG_DIR LLAMA_BIN
#   WIRED_CAP SWAP_CAP   guard limits in MiB (13312, 1024)
#
#   ./serve.sh                       # 1 x 128k, :8090 (default)
#   CTX=262144 NCMOE=20 ./serve.sh   # 1 x 256k, slower
# Extra arguments go to llama-server. Stop with Ctrl-C.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${LLAMA_BIN:-$HOME/opt/llama-cpp-b13710/llama-b13710/llama-server}"
MODEL="${MODEL:-$ROOT/models/Qwen4-35B-A3B-UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf}"
CTX="${CTX:-131072}"
NP="${NP:-1}"
NCMOE="${NCMOE:-16}"
KV="${KV:-q4_0}"
UB="${UB:-256}"
THREADS="${THREADS:-6}"
CTXCP="${CTXCP:-2}"
PORT="${PORT:-8090}"
HOST="${HOST:-127.0.0.1}"
ALIAS="${ALIAS:-Qwen4-35B-A3B}"
WIRED_CAP="${WIRED_CAP:-13312}"
SWAP_CAP="${SWAP_CAP:-1024}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
LOG="$LOG_DIR/llama.$PORT.log"

if [ ! -x "$BIN" ]; then
  echo "serve: llama-server not found at $BIN; see README, 'Install'" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "serve: weights not found at $MODEL; see README, 'Install'" >&2
  exit 1
fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "serve: port $PORT is already in use" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"

ARGS=(-m "$MODEL"
      -c "$CTX" -np "$NP" -b 2048 -ub "$UB"
      -ngl 99 -ncmoe "$NCMOE" -fit off
      -fa on -ctk "$KV" -ctv "$KV"
      -lm mmap -lzm on -ot per_layer_token_embd=CPU
      -cram 0 --no-cache-idle-slots -ctxcp "$CTXCP"
      -t "$THREADS"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01
      --host "$HOST" --port "$PORT"
      --no-webui --metrics
      --alias "$ALIAS" --jinja)
if [ "$NP" -gt 1 ]; then ARGS+=(-kvu -sps 0.5); fi

echo "serve: llama.cpp $(basename "$MODEL") slots=$NP ctx=$CTX ub=$UB kv=$KV ncmoe=$NCMOE"
echo "serve: http://$HOST:$PORT/v1  model id: $ALIAS  log: $LOG"
exec python3 "$ROOT/scripts/mac_guard.py" --log "$LOG" --label "serve-$PORT" \
  --wired-cap-mib "$WIRED_CAP" --swap-cap-mib "$SWAP_CAP" -- \
  "$BIN" "${ARGS[@]}" "$@"
