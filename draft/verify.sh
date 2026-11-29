#!/bin/bash
# One-command verification of a trained draft: write the GGUF, held-out acceptance, engine A/B.
# Usage: verify.sh [npz default=draft/draft_retrained.npz]
set -e
NPZ="${1:-draft/draft_retrained.npz}"
GGUF=/tmp/draft_retrained.gguf
UV=/Users/zach/.local/share/uv/tools/mlx-lm/bin/python
M=/Users/zach/opt/models/Inkling-2-Mini-Q4_K_M.gguf
B=~/opt/erisinky-fork/target/release/inkling
cd /Users/zach/qwenrunner
echo "=== write GGUF ==="
$UV draft/write_gguf.py --npz "$NPZ" --out "$GGUF" 2>&1 | tail -1
echo "=== held-out acceptance (taps_p1) ==="
$UV draft/train_draft.py --eval --data draft/corpus/taps_p1.bin --draft-gguf "$GGUF" --chunk 16 --max-pos 4096 2>&1 | tail -1
echo "=== engine A/B (844-tok prompt, n=64) ==="
INK_CHECK=1 $B spec -m $M --draft "$GGUF" --raw -f /tmp/taps_prompt.txt -n 64 -c 65536 2>&1 | grep -E "accepted \(|greedy check|spec decode"