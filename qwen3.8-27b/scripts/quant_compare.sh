#!/usr/bin/env bash
# quant_compare.sh — which quant is worth serving on this Mac?
#
# Two questions per quant, both under the memory guard:
#
#   1. Quality: perplexity on data/ppl_corpus.txt (Project Gutenberg 1342),
#      -c 512 --chunks 40 -- the exact protocol of the iMac measurements in
#      RESULTS.md at 416faf6, so the numbers are directly comparable.
#      Perplexity is deterministic and load-insensitive, so it is the one part
#      of this comparison that a busy desktop cannot corrupt.
#   2. Speed in the serving layout: scripts/server_ab.py at the full 128k
#      context, with its default flags (serve.sh's layout). A quant whose
#      layout trips the guard does not fit, whatever its speed would have been.
#
# Perplexity runs fully on Metal at a 512 context, so it needs ~1.5 GiB more
# Metal than the serving layout; a quant much larger than ~10 GB will be killed
# by the guard here before it is ever served.
#
# Usage: MODELS="models/a.gguf models/b.gguf" ./scripts/quant_compare.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODELS="${MODELS:-models/Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf}"

mkdir -p logs
echo "=== quant compare start $(date +%T)"
for m in $MODELS; do
    q="$(basename "$m" .gguf)"
    echo "--- perplexity $q $(date +%T)"
    python3 scripts/guard.py --label "ppl-$q" --out results/ppl.jsonl \
        --log "logs/ppl-$q.log" -- \
        build/bin/llama-perplexity -m "$m" -f data/ppl_corpus.txt \
        -c 512 --chunks 40 -ngl 99 -t 4 || true
    grep -h 'Final estimate' "logs/ppl-$q.log" || echo "no estimate (see logs/ppl-$q.log)"

    echo "--- 128k serving layout $q $(date +%T)"
    python3 scripts/server_ab.py --model "$m" --ctx 131072 --prompt-chars 2000 \
        --arm base --n-predict 128 --keep-going --out results/quant_speed.jsonl
done
echo "=== quant compare done $(date +%T)"
