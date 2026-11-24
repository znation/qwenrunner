#!/usr/bin/env bash
# quantize_inkling_m1.sh — make the 8.3 GB model erisinky runs on 16 GB:
# Q2_K gate_up experts, Q2_0 down experts, Q4_K/Q6_K dense, F32 norms/router.
# Source: the Q4_K_M GGUF (or any 24-layer Inkling 2 Mini GGUF).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-$HOME/opt/llama-cpp/build/bin/llama-quantize}"
SRC="${1:-$HOME/opt/inkling/Inkling-2-Mini-Q4_K_M.gguf}"
OUT="${2:-$HOME/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf}"
"$LLAMA_QUANTIZE" --allow-requantize \
  --tensor-type-file "$ROOT/scripts/inkling-q2k-expert-types.txt" \
  "$SRC" "$OUT" Q2_K
ls -lh "$OUT"
