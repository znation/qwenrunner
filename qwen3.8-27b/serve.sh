#!/usr/bin/env bash
# serve.sh — launch llama-server for Qwen-3.8-27B on a 16 GiB M1 Pro MacBook Pro,
# with a 128k context, under the memory watchdog that keeps the desktop usable.
#
# One rule decides everything here: the Mac must stay responsive. CPU, GPU and
# desktop share 16 GiB of unified memory, and Metal *wires* whatever it touches.
# Measured (RESULTS.md): re-reading spilled layers from the SSD froze the
# desktop, and a 128k KV cache in Metal pushed free memory to 1 %. So:
#
#   * weights: ISTA-DASLab's GSQ-RCO IQ2_S (9.6 GB file), every block on Metal.
#   * output head on the CPU (-ot '^output=CPU'): output.weight sits at file
#     offset 0, and on Metal it would pull the whole file into the wired map.
#   * KV cache + recurrent state in ordinary memory (-nkvo). The 128k q4_0 cache
#     is 2.25 GiB allocated, but macOS compresses the part a conversation has
#     not reached yet (measured 2.1 of 2.5 GiB compressed), so it costs RAM only
#     as the context fills. The price is generation speed: ~3.15 t/s here vs
#     6.6 t/s with an 8k cache on Metal, because the token graph then splits
#     between Metal and the CPU at every layer.
#   * -t 4 -ub 256: 2-4 threads are equivalent and 8 is 18 % slower; -ub 256 and
#     512 measured identical, and 256 holds slightly less Metal memory.
#   * -np 2 -kvu: two slots sharing one 128k pool (each may use all of it), so
#     an agent's side request (a title, a summary) does not evict the main
#     conversation and force a re-prefill. Same speed and memory as one slot.
#   * --cache-ram 0 --ctx-checkpoints 4: the server's defaults would let saved
#     prompt states grow to 8 GiB and keep up to 32 recurrent-state checkpoints
#     (~150 MiB each) per slot -- RAM this machine does not have to spare.
#   * MTP off: drafts were accepted 88 % of the time, yet generation fell to
#     2.29 t/s -- the draft head adds its own split-heavy graph.
#
# Low Power Mode is expected to be ON; every figure in RESULTS.md was measured
# with it on.
#
# Overridable via env (anything unset is derived):
#   MODEL CTX THREADS NGL OT NKVO BATCH UBATCH CTK CTV FA NP SPEC SPEC_N_MAX
#   CACHE_RAM CTXCP HOST PORT STALL_MS WIRED_CAP MIN_FREE PRESSURE_KILL_S
#   SWAP_CAP
#
#   ./serve.sh                       # 128k context
#   PORT=8081 ./serve.sh             # any setting via env
# Extra args are appended verbatim to the llama-server command line.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "serve: this tree is tuned for an Apple Silicon Mac; found $(uname -s)/$(uname -m)." >&2
    exit 1
fi
if [ ! -x "$ROOT/build/bin/llama-server" ]; then
    echo "serve: $ROOT/build/bin/llama-server is missing; run ./scripts/build.sh." >&2
    exit 1
fi

MODEL="${MODEL:-$ROOT/models/Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf}"
if [ ! -f "$MODEL" ]; then
    echo "serve: model $MODEL not found; see README \"Prerequisites\"." >&2
    exit 1
fi
CTX="${CTX:-131072}"
THREADS="${THREADS:-4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"

NGL="${NGL:-99}"
OT="${OT:-^output=CPU}"
NKVO="${NKVO:-1}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-256}"
CTK="${CTK:-q4_0}"
CTV="${CTV:-q4_0}"
FA="${FA:-on}"
NP="${NP:-2}"
SPEC="${SPEC:-none}"
SPEC_N_MAX="${SPEC_N_MAX:-3}"
CACHE_RAM="${CACHE_RAM:-0}"
CTXCP="${CTXCP:-4}"

# The guard's limits (scripts/guard.py). The stall probe is the one that
# measures what a user feels; the rest are backstops. The swap cap is wider
# than guard.py's experiment default (1024): filling the 128k cache brings its
# 2.25 GiB back into RAM, and some of that comes from idle desktop memory --
# measured +1909 MiB of swap at the full 130k with stall probes never above
# 103 ms. At 1024 the guard stopped a 128k prompt at 108k tokens.
STALL_MS="${STALL_MS:-1000}"
WIRED_CAP="${WIRED_CAP:-13312}"
MIN_FREE="${MIN_FREE:-5}"
PRESSURE_KILL_S="${PRESSURE_KILL_S:-2}"
SWAP_CAP="${SWAP_CAP:-3072}"

ARGS=(
    -m "$MODEL" -c "$CTX" -t "$THREADS" -ngl "$NGL"
    -b "$BATCH" -ub "$UBATCH" -ctk "$CTK" -ctv "$CTV" -fa "$FA"
    -np "$NP" -kvu --cache-ram "$CACHE_RAM" --ctx-checkpoints "$CTXCP"
    --host "$HOST" --port "$PORT"
)
[ -n "$OT" ] && ARGS+=(-ot "$OT")
[ "$NKVO" = "1" ] && ARGS+=(-nkvo)
[ "$SPEC" != "none" ] && ARGS+=(--spec-type "$SPEC" --spec-draft-n-max "$SPEC_N_MAX")

mkdir -p "$ROOT/logs"

echo "serve: model=$(basename "$MODEL") ctx=$CTX threads=$THREADS np=$NP"
echo "serve: -ngl $NGL ${OT:+-ot $OT }$([ "$NKVO" = 1 ] && echo '-nkvo ')-b $BATCH -ub $UBATCH -ctk $CTK -ctv $CTV -fa $FA spec=$SPEC"
echo "serve: limits: stall<${STALL_MS}ms wired<=${WIRED_CAP}MiB free>=${MIN_FREE}% critical<${PRESSURE_KILL_S}s swap+<=${SWAP_CAP}MiB"
echo "serve: baseline $(python3 "$ROOT/scripts/guard.py" --snapshot)"
echo "serve: http://$HOST:$PORT  log: $ROOT/logs/serve.log"

exec python3 "$ROOT/scripts/guard.py" --label serve --log "$ROOT/logs/serve.log" \
    --max-stall-ms "$STALL_MS" --wired-cap-mib "$WIRED_CAP" --min-free-pct "$MIN_FREE" \
    --pressure-kill-s "$PRESSURE_KILL_S" --swap-cap-mib "$SWAP_CAP" -- \
    "$ROOT/build/bin/llama-server" "${ARGS[@]}" "$@"
