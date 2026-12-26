#!/usr/bin/env bash
# serve_quad.sh — OpenAI-compatible server for four Inkling lanes on this M1 Pro.
#
# Up to four sequences decode together with shared dense weights; each lane has
# its own 16k context. A request that arrives while others are decoding is
# prefilled into a free lane; prefill pauses the active batch, then all busy
# lanes resume together. Each lane keeps prefix checkpoints (conv state + 1024-key
# sliding-window ring) at the shared system boundary and at each prompt end, so
# a follow-up sharing that prefix prefills only the new suffix.
#
# Usage: scripts/serve_quad.sh
#   env: ERISINKY_DIR (default ~/opt/erisinky-latest)
#        MODEL        (default ~/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf)
#        CTX          per-lane context (default 16384; below the 64k
#                     tumwater minimum and refused unless ALLOW_SUB64K=1)
#        HOST PORT ALIAS EFFORT
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ERISINKY_DIR:-$HOME/opt/erisinky-latest}"
BIN="${ERISINKY_BIN:-$DIR/target/release/inkling}"
MODEL="${MODEL:-$HOME/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf}"
CTX="${CTX:-16384}"
MIN_CTX="${MIN_CTX:-65536}"
if [ "$CTX" -lt "$MIN_CTX" ] && [ "${ALLOW_SUB64K:-0}" != "1" ]; then
  echo "serve_quad: $CTX per lane is below the $MIN_CTX tumwater minimum" >&2
  echo "serve_quad: erisinky quad cannot serve 4 x 64k; use ./serve_inkling.sh" >&2
  echo "serve_quad: set ALLOW_SUB64K=1 only for non-tumwater experiments" >&2
  exit 2
fi
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
ALIAS="${ALIAS:-Inkling-2-Mini}"
EFFORT="${EFFORT:-high}"
if [ ! -x "$BIN" ]; then
  echo "serve_quad: build first: scripts/build_erisinky_latest_m1.sh" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "serve_quad: weights not found at $MODEL" >&2
  echo "serve_quad: see README, 'Weights'" >&2
  exit 1
fi
ARGS=(-m "$MODEL" -c "$CTX" --host "$HOST" --port "$PORT" --alias "$ALIAS" --effort "$EFFORT")
if [ "${KV8:-0}" = "1" ]; then ARGS+=(--kv8); fi
echo "serve_quad: $BIN model=$(basename "$MODEL") ctx=$CTX/lane lanes=4 kv8=${KV8:-0} http://$HOST:$PORT/v1"
exec "$BIN" serve "${ARGS[@]}" "$@"
