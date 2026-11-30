#!/bin/bash
# build_tw_corpus.sh <fixture.json> <out_prefix> [turn=first|deep] [n_dec=10000]
# Build a FAITHFUL chat-template tumwater corpus: for each session in the replay fixture, render its
# request through the engine's exact chat template (server::render — the same renderer `serve` uses),
# then tapsdump the rendered prompt into <out_prefix>_<i>.bin.
#
# turn=first : requests[0]  (~7-13k prefill, shallow; matches the earlier flatten corpus for A/B)
# turn=deep  : requests[-1] (~25-90k prefill, the real fleet depth; larger/expensive)
#
# Requires: inkling built with the `render` subcommand (fork m5max).
set -eu
FIX="${1:?fixture.json}"; OUT="${2:?out prefix}"; TURN="${3:-first}"; NDEC="${4:-10000}"
B=${ERISINKY_BIN:-$HOME/opt/erisinky-fork/target/release/inkling}
M=${MODEL:-$HOME/opt/models/Inkling-2-Mini-Q4_K_M.gguf}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
# Split the fixture into one request JSON per session at the chosen turn, then render
/Users/zach/.local/share/uv/tools/mlx-lm/bin/python - "$FIX" "$TMP" "$TURN" <<'PY'
import json, sys, os
fx, tmp, turn = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
for i, s in enumerate(fx["sessions"]):
    reqs = s["requests"]
    r = reqs[0] if turn == "first" else reqs[-1]
    json.dump({"messages": r["messages"]}, open(os.path.join(tmp, "req_%d.json" % i), "w"))
    print("%d\t%s\t%d" % (i, s["role"], r["prompt"]))
PY
for req in "$TMP"/req_*.json; do
  i=$(basename "$req" .json | sed 's/req_//')
  "$B" render -f "$req" > "$TMP/prompt_$i.txt" 2>/dev/null
  "$B" tapsdump -m "$M" --raw -f "$TMP/prompt_$i.txt" -n "$NDEC" -c 65536 --ref "${OUT}_$i.bin" 2>&1 | sed 's/^/  /'
done
echo "wrote ${OUT}_*.bin"
