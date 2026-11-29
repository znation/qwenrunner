#!/bin/bash
# M3: collect (taps, next-token) data from the fleet model on the corpus slices.
# One taps.bin per slice: prompt prefill (~6k tok) + 10000 decoded positions.
set -e
M=/Users/zach/opt/models/Inkling-2-Mini-Q4_K_M.gguf
B=~/opt/erisinky-fork/target/release/inkling
cd /Users/zach/qwenrunner
for i in 0 1 2 3 4 5; do
  out=draft/corpus/taps_p$i.bin
  [ -f "$out" ] && { echo "skip p$i (exists)"; continue; }
  echo "== p$i =="
  $B tapsdump -m $M --raw -f draft/corpus/p$i.txt -n 10000 -c 65536 --ref "$out" 2>&1 | tail -1
done
echo "done: $(du -sh draft/corpus/taps_p*.bin | wc -l) files"
