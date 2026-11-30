#!/usr/bin/env bash
# serve_quad.sh — OpenAI-compatible server for four Inkling lanes on this M1 Pro.
#
# Up to four sequences decode together with shared dense weights; each lane has
# its own 16k context. Requests are collected into a batch. A request that
# arrives while a batch is decoding waits for the next batch (the engine cannot
# mix a large prefill with an active batched decode on this M1).
#
# Usage: scripts/serve_quad.sh
#   env: ERISINKY_DIR (default ~/opt/erisinky-latest)
#        MODEL        (default ~/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf)
#        CTX          per-lane context (default 16384)
#        HOST PORT ALIAS EFFORT
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ERISINKY_DIR:-$HOME/opt/erisinky-latest}"
BIN="${ERISINKY_BIN:-$DIR/target/release/inkling}"
MODEL="${MODEL:-$HOME/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf}"
CTX="${CTX:-16384}"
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
echo "serve_quad: $BIN model=$(basename "$MODEL") ctx=$CTX/lane lanes=4 http://$HOST:$PORT/v1"
exec "$BIN" serve -m "$MODEL" -c "$CTX" --host "$HOST" --port "$PORT" --alias "$ALIAS" --effort "$EFFORT" "$@"
