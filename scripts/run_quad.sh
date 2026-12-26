#!/usr/bin/env bash
# run_quad.sh — four Inkling streams decoded together on this M1 Pro.
#
# Usage: run_quad.sh P1 P2 P3 P4 [TOKENS]
#   env: ERISINKY_DIR (default ~/opt/erisinky-latest)
#        MODEL       (default ~/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf)
#        CTX         per-stream context (default 16384; under the 64k
#                    tumwater minimum; refused unless ALLOW_SUB64K=1)
#        INK_CHUNK   prefill chunk (default 512; 1024 OOMs at 4x16k)
set -euo pipefail
if [ $# -lt 4 ]; then
  echo "usage: $0 P1 P2 P3 P4 [TOKENS]" >&2
  exit 2
fi
DIR="${ERISINKY_DIR:-$HOME/opt/erisinky-latest}"
BIN="$DIR/target/release/inkling"
MODEL="${MODEL:-$HOME/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf}"
CTX="${CTX:-16384}"
MIN_CTX="${MIN_CTX:-65536}"
if [ "$CTX" -lt "$MIN_CTX" ] && [ "${ALLOW_SUB64K:-0}" != "1" ]; then
  echo "run_quad: $CTX per lane is below the $MIN_CTX tumwater minimum" >&2
  echo "run_quad: erisinky quad cannot serve 4 x 64k; use ./serve_inkling.sh" >&2
  exit 2
fi
TOKENS="${5:-16}"
export INK_CHUNK="${INK_CHUNK:-512}"
if [ ! -x "$BIN" ]; then echo "run_quad: build first: scripts/build_erisinky_latest_m1.sh" >&2; exit 1; fi
if [ ! -f "$MODEL" ]; then echo "run_quad: weights not found at $MODEL" >&2; exit 1; fi
ARGS=(quad -m "$MODEL" -c "$CTX" -f "$1" -f2 "$2" -f3 "$3" -f4 "$4"
      -n "$TOKENS" --greedy --out1 out1.txt --out2 out2.txt --out3 out3.txt --out4 out4.txt)
if [ "${KV8:-0}" = "1" ]; then ARGS+=(--kv8); fi
exec "$BIN" "${ARGS[@]}"
