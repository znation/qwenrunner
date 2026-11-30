#!/bin/bash
# eval_row.sh <label> <drafter.gguf> <data.bin> <decoded_start> <prompt.txt> <max_pair>
# Prints one TSV-ish row: teacher-forced per-token acceptance + live spec (per-token/accepted/tok-s/parity).
set -u
UV=/Users/zach/.local/share/uv/tools/mlx-lm/bin/python
B=~/opt/erisinky-fork/target/release/inkling
M=/Users/zach/opt/models/Inkling-2-Q4_K_M.gguf
LABEL="$1"; DRAFT="$2"; DATA="$3"; START="$4"; PROMPT="$5"; MAXP="${6:-22000}"
ROOT=/Users/zach/qwenrunner
# teacher-forced per-token acceptance over the decoded region of DATA
TF=$($UV "$ROOT/draft/train_draft.py" --eval --data "$DATA" --draft-gguf "$DRAFT" \
      --starts "$START" --max-pos "$MAXP" 2>&1 | grep -E "EVAL acceptance" | sed -E 's/.*= *([0-9.]+)%.*/\1/')
# live engine spec
LIVE=$(INK_CHECK=1 timeout 400 "$B" spec -m "$M" --draft "$DRAFT" --raw -f "$PROMPT" -n 200 -c 65536 2>&1)
PT=$(echo "$LIVE" | grep -E "per-token match:" | sed -E 's/.*= *([0-9.]+)%.*/\1/')
ACC=$(echo "$LIVE" | grep -E "accepted \(" | sed -E 's/.*accepted \(([0-9]+)%.*/\1/')
TOS=$(echo "$LIVE" | grep -E "spec decode" | sed -E 's/.* ([0-9.]+) tok\/s.*/\1/')
PAR=$(echo "$LIVE" | grep -E "greedy check" | sed -E 's/.*greedy check: ([0-9]+\/[0-9]+).*/\1/')
echo -e "${LABEL}\tTF_per-token=${TF:-?}%\tlive_per-token=${PT:-?}%\taccepted=${ACC:-?}%\ttok/s=${TOS:-?}\tparity=${PAR:-?}"
