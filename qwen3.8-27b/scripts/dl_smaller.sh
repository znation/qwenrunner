#!/bin/bash
# Sequential, resumable download of the quants compared in RESULTS.md.
# UD-IQ3_XXS is the serve.sh default; UD-Q3_K_XL and UD-Q4_K_M are the larger,
# higher-quality quants that spill to disk on a 16 GiB Mac.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/models"
cd "$ROOT/models"
BASE=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
for f in Qwen3.8-27B-UD-IQ3_XXS.gguf Qwen3.8-27B-UD-Q3_K_XL.gguf Qwen3.8-27B-UD-Q4_K_M.gguf; do
  echo "=== $(date +%T) start $f"
  curl -fL --retry 8 --retry-delay 5 -C - -o "$f" "$BASE/$f" || echo "=== FAILED $f rc=$?"
  ls -la "$f" 2>/dev/null
done
echo "=== $(date +%T) ALL DONE"
