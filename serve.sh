#!/usr/bin/env bash
# serve.sh — serve the tumwater fleet on this M5 Max. By default it runs two
# engines on two ports: 4 lanes of Inkling 2 Mini on ErisInky (:8090) beside 1
# lane of Qwen3.8-Flash-Next on Splash (:8091). ENGINE=erisinky or
# ENGINE=splash runs either one alone.
#
# Both engines are OpenAI-compatible; they reject a model id they do not serve,
# so clients choose the model by base URL: :8090 is Inkling 2 Mini (plus the old
# 27B ids), :8091 is Qwen3.8-Flash-Next (plus the old 27B ids).
#
# Inkling 2 Mini (Q4_K_M) is the fleet's default model because it measured
# Flash-Next-equal turns/min at 1/3 the memory with much better TTFT
# (RESULTS.md, "Inkling 2 Mini day 0"): 17.24 vs 16.6-17.7 turns/min, 30.4 vs
# 93 GiB, TTFT p90 6.1 vs 20-21 s. Flash-Next is kept beside it for its
# per-stream decode, 125B-class quality, and vision (Inkling Q4_K_M is
# text-only). Its measured 4-lane peak is 93 GiB; one lane is lower but
# unmeasured, and the pair lives near this box's 112 GiB working set.
#
# Why Splash was the original default: measured on this machine by replaying
# real tumwater pi sessions (scripts/tumwater_replay.py: 4 sessions at once,
# ~42k-token median request, ~750 new tokens and a few hundred out per turn —
# the shape of 19k recorded tumwater turns). RESULTS.md, "Engine shoot-out".
#
#   engine (format)                       turns/min  agg out t/s  TTFT p90
#   Splash 1.6.0 (MLX 4-bit + DFlash2)       15.0       63.8        10.0 s
#   Kapitsa 0.2.31 (27b 4-bit + DFlash2)     10.7       45.4         4.7 s
#   mlx-serve 26.11.2, 32 GB prefix cache    10.7       17.3        31.0 s
#   oMLX 0.7.3 (MLX 4-bit + DFlash2)          6.6       26.1        12.8 s
#   mlx-serve 26.11.2, as shipped (NP=2)       3.9        6.3       128   s
#
# The difference is batched speculation: Splash runs its DFlash2 draft/verify
# cycle across all four lanes at once, so each stream keeps ~29 t/s at depth
# while three others decode beside it. mlx-serve's speculation is a
# single-stream win (73 t/s alone) that collapses to ~16 t/s per stream once
# four sessions overlap, and its default prefix-cache budget holds only one
# 128k session, so the other three re-prefill 40-55k tokens every turn.
#
# Env (anything unset is derived):
#   ENGINE   both (default: ErisInky + Splash on two ports) | erisinky
#            (Inkling 2 Mini on the Rust+Metal fork's OpenAI server, ~30 GiB) |
#            splash (Flash-Next 125B) | inkling (Inkling 2 on llama.cpp, much
#            slower, ~39 GiB) | mlx-serve (kept)
#   MODEL    the weights; per-engine default below. ENGINE=both takes
#            MODEL_ERISINKY / MODEL_SPLASH instead, so one MODEL cannot leak
#            into the wrong engine.
#   CTX      context per session, tokens (default: splash 262144, others
#            131072; inkling 81920). In both mode one exported CTX applies to
#            both engines.
#   NP       concurrent sessions (default: splash 2, others 4 — tumwater's
#            fleet). ENGINE=both pins Splash to 1 lane and leaves ErisInky at 4
#            unless NP is exported. Splash takes it as
#            --max-concurrent-requests (1-8); more than that queues. mlx-serve
#            takes it as --max-concurrent and sizes its prefix cache from it.
#   PORT     ErisInky (and single-engine) port, default 8090
#   SPLASH_PORT  Splash port in both mode, default PORT+1 (8091)
#   HOST LOG_DIR
#   CACHE_MB mlx-serve only: prefix-cache budget (default: NP sessions x 8 GB)
#   MTP      mlx-serve only: 0 turns speculation off
#
#   ./serve.sh                       # both: Inkling 4 lanes :8090 + Flash-Next 1 lane :8091
#   ENGINE=erisinky ./serve.sh       # Inkling 2 Mini (ErisInky), 4 lanes, :8090
#   ENGINE=splash ./serve.sh         # Flash-Next IQ3_S on Splash, 2 lanes x 256K, :8090
#   ENGINE=mlx-serve ./serve.sh      # the older 27B engine, cache fixed for NP
#   ENGINE=inkling ./serve.sh        # Inkling 2 Mini (llama.cpp), 4 slots, :8090
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="${ENGINE:-both}"
CTX_SET="${CTX+1}"
NP_SET="${NP+1}"
CTX="${CTX:-131072}"
# Four concurrent sessions: tumwater's fleet runs four role instances against
# this server, and every engine measured here is at its best with one lane per
# session (fewer lanes queue whole turns behind each other's decode).
NP="${NP:-4}"
PORT="${PORT:-8090}"
SPLASH_PORT="${SPLASH_PORT:-$(( PORT + 1 ))}"
HOST="${HOST:-127.0.0.1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$ENGINE.$PORT.log"

# The ids clients send. The default model is Inkling 2 Mini; every engine
# announces it as primary and still accepts the old 27B ids the clients
# currently send, so a restart needs no client change. ENGINE=splash inverts
# the primary to Qwen3.8-Flash-Next for the Flash-Next setup.
ALIAS="${ALIAS:-Inkling-2-Mini}"
OLD_ID="Qwen3.8-27B"
LEGACY_ID="Qwen3.8-27B-MLX-Serve-4bit"

# Opt-in A/B of the DSpark spec-decode head vs dense decode (single-stream; NOT
# yet integrated into the 4-lane serve). Measured at 5.6k ctx on this box:
# spec 14.3 t/s vs dense 96.2 t/s, 1% acceptance, and the spec output DIVERGES
# from greedy (0/128 tokens identical) at depth (it matched only at ~20-token
# contexts). So the spec head is neither correct-at-depth nor faster; this flag
# exists to re-measure it. `SPEC_A_B=1 ./serve.sh` runs both and exits.
if [ -n "${SPEC_A_B:-}" ]; then
  BIN="${ERISINKY_BIN:-$HOME/opt/erisinky-fork/target/release/inkling}"
  [ -x "$BIN" ] || { echo "spec A/B: erisinky binary not found (build znation/erisinky @m5max)" >&2; exit 1; }
  MODEL="${MODEL:-$HOME/opt/models/Inkling-2-Mini-Q4_K_M.gguf}"
  DRAFT="${SPEC_DRAFT:-$HOME/opt/erisinky-fork/draft/draft_twf.gguf}"  # faithful-tumwater drafter (best for tumwater); upstream dspark is untrained
  PROMPT_F="${SPEC_PROMPT:-$ROOT/data/long_prompt.txt}"
  [ -f "$DRAFT" ] || { echo "spec A/B: drafter not found at $DRAFT (download unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf)" >&2; exit 1; }
  echo "== dense (single-stream decode) =="
  "$BIN" bench -m "$MODEL" -f "$PROMPT_F" -n 128 --greedy -c 8192 2>&1 | grep -oE "prompt .*" || true
  echo "== spec (greedy-equivalent DSpark, $DRAFT) =="
  INK_CHECK=1 "$BIN" spec -m "$MODEL" --draft "$DRAFT" -f "$PROMPT_F" -n 128 -c 8192 2>&1 | grep -E "spec decode|accepted \(|greedy check" || true
  exit 0
fi

case "$ENGINE" in
both)
  # Two engines, two ports. Each child re-enters this script with one ENGINE,
  # so the per-engine models, args, and logs stay in one place. MODEL_ERISINKY
  # and MODEL_SPLASH are the per-engine overrides; MODEL itself is dropped so a
  # leftover export cannot point the wrong engine at the wrong weights.
  echo "serve: both — erisinky :$PORT (Inkling 2 Mini, 4 lanes) + splash :$SPLASH_PORT (Flash-Next, 1 lane)"
  echo "serve: logs: $LOG_DIR/erisinky.$PORT.log  $LOG_DIR/splash.$SPLASH_PORT.log"
  ENGINE=erisinky MODEL="${MODEL_ERISINKY:-}" "$0" "$@" &
  P_ERIS=$!
  ENGINE=splash PORT="$SPLASH_PORT" NP=1 MODEL="${MODEL_SPLASH:-}" "$0" "$@" &
  P_SPLASH=$!
  cleanup() {
    trap - INT TERM EXIT
    kill "$P_ERIS" "$P_SPLASH" 2>/dev/null || true
  }
  trap cleanup INT TERM EXIT
  # If either engine fails to start (missing binary, busy port), stop the other
  # instead of leaving half the fleet up. bash 3.2 (macOS) has no `wait -n`, and
  # the trap must not reap the children the loop is about to wait on.
  set +e
  while :; do
    if ! kill -0 "$P_ERIS" 2>/dev/null; then
      wait "$P_ERIS" 2>/dev/null; STATUS=$?
      break
    fi
    if ! kill -0 "$P_SPLASH" 2>/dev/null; then
      wait "$P_SPLASH" 2>/dev/null; STATUS=$?
      break
    fi
    sleep 1
  done
  cleanup
  wait "$P_ERIS" 2>/dev/null
  wait "$P_SPLASH" 2>/dev/null
  exit "$STATUS"
  ;;

splash)
  BIN="$(command -v splash || true)"
  if [ -z "$BIN" ]; then
    echo "serve: splash not found. Install it: brew install incoai/tap/splash" >&2
    exit 1
  fi
  # Qwen3.8-Flash-Next, GSQ-RCO GGUF at IQ3_S (83.6 GB). Measured on this
  # machine: 17.7/16.6 turns/min, 92-101 agg out t/s, 119-127 stream t/s at
  # 93 GiB peak (RESULTS.md). IQ3_S is task-parity with the unquantised model
  # (93.3 vs 93.1); the lighter Q2_0 (66.4 GB) costs ~4 points, unnecessary at
  # 128 GB. Splash pairs it with the incoai Flash-Next DFlash2 drafter and
  # downloads both on first start. Vision (mmproj) is on by default, which
  # tumwater needs for image/PDF turns. The previous 27B default was
  # mlx-community/Qwen3.8-27B-4bit; set MODEL=... to restore it.
  MODEL="${MODEL:-ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S}"
  # Splash serves Flash-Next, so its primary alias defaults to that (the
  # top-of-file default is Inkling-2-Mini for the erisinky default).
  [ "$ALIAS" = "Inkling-2-Mini" ] && ALIAS=Qwen3.8-Flash-Next
  # Default to fewer, deeper sessions: 2 lanes of the model's native 256K
  # window (no YaRN), for work that needs context over fleet concurrency.
  # NP=4 CTX=131072 restores the measured 4-lane arm in RESULTS.md.
  [ -n "$CTX_SET" ] || CTX=262144
  [ -n "$NP_SET" ] || NP=2
  if [ "$CTX" -gt 262144 ]; then
    echo "serve: note: CTX=$CTX exceeds the 262144 native window; Splash enables static YaRN, which rescales positions at every length, so outputs can differ even on short prompts" >&2
  fi
  SPLASH_NP="$NP"
  if [ "$SPLASH_NP" -gt 8 ]; then
    echo "serve: note: Splash runs at most 8 requests at once; NP=$NP queues the rest" >&2
    SPLASH_NP=8
  fi
  # --idle-release off: the default unwires the weights after 10 idle minutes,
  #   which makes the next tumwater turn after a quiet spell pay a reload.
  # --max-context: per conversation; 256K is the model's native window, so no
  #   YaRN scaling is applied.
  ARGS=(serve --model "$MODEL" --host "$HOST" --port "$PORT"
        --max-context "$(( CTX / 1024 ))K" --no-webui --idle-release off
        --max-concurrent-requests "$SPLASH_NP"
        --served-model-name "$ALIAS" --served-model-name "$OLD_ID"
        --served-model-name "$LEGACY_ID" --announce-served-name)
  echo "serve: splash model=$MODEL ctx=$CTX lanes=$SPLASH_NP alias=$ALIAS (+$OLD_ID +$LEGACY_ID)"
  echo "serve: http://$HOST:$PORT/v1  log: $LOG"
  exec "$BIN" "${ARGS[@]}" "$@" > >(tee -a "$LOG") 2>&1
  ;;

inkling)
  # Inkling 2 Mini (Thinking Machines, 2026-11-20) on llama.cpp, day-0 GGUF.
  # Replacement for the Flash-Next default ONLY if you accept much lower
  # throughput and ~27B-class quality: measured on this machine with the same
  # tumwater replay (RESULTS.md, "Inkling 2 Mini"): 7.26 turns/min, 30.3 agg
  # out t/s, 12.9 stream t/s p50 (Flash-Next: 16.6-17.7 / 92-101 / 119-127)
  # at 38.5 GiB peak and better TTFT tails. No speculative decoding exists for
  # this arch on Metal yet. IQ4_NL has no mmproj, so text-only.
  BIN="${INKLING_BIN:-$HOME/opt/llama.cpp/build/bin/llama-server}"
  [ -x "$BIN" ] || BIN="$(command -v llama-server || true)"
  if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
    echo "serve: llama-server not found (build ~/opt/llama.cpp or brew install llama.cpp)" >&2
    exit 1
  fi
  MODEL="${MODEL:-$HOME/opt/inkling/Inkling-2-Mini-IQ4_NL.gguf}"
  # -c is the TOTAL context across all NP slots; 81920/slot holds the replay's
  # deepest turns. KV q8_0 halves the 144 KiB/token (per-visit) cache. The top
  # of this file defaulted CTX to the splash 131072, so only override then.
  [ "$CTX" = "131072" ] && CTX=81920
  ARGS=(-m "$MODEL" --host "$HOST" --port "$PORT" -c "$(( CTX * NP ))" -np "$NP"
        --alias "$ALIAS" -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --no-webui --temp 0.6)
  echo "serve: inkling model=$MODEL ctx_total=$(( CTX * NP )) slots=$NP alias=$ALIAS"
  echo "serve: http://$HOST:$PORT/v1  log: $LOG"
  exec "$BIN" "${ARGS[@]}" "$@" > >(tee -a "$LOG") 2>&1
  ;;

erisinky)
  # Inkling 2 Mini on ErisInky's OpenAI server (znation/erisinky@m5max: Rust +
  # Metal 4, mmaps GGUF, lanes decode together in batched steps; m5max tracks
  # upstream main + M5 split-K + the ported serve). Measured on the same
  # tumwater replay (RESULTS.md, "Inkling 2 Mini day 0"): 18.07 turns/min vs
  # Flash-Next's 16.6-17.7 at 30.2 GiB (vs 93) and TTFT p90 6.0 s (vs 20-21),
  # with Inkling's ~27B-class quality rather than Flash-Next's.
  # Requires the m5max build of the fork; ~/opt/models/Inkling-2-Mini-Q4_K_M.
  BIN="${ERISINKY_BIN:-$HOME/opt/erisinky-fork/target/release/inkling}"
  [ -x "$BIN" ] || BIN="$(command -v inkling || true)"
  if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
    echo "serve: erisinky binary not found (build znation/erisinky @m5max into ~/opt/erisinky-fork)" >&2
    exit 1
  fi
  MODEL="${MODEL:-$HOME/opt/models/Inkling-2-Mini-Q4_K_M.gguf}"
  # conversation KV cache: the binary's 8192 MiB default evicts 4 x ~55k-token
  # sessions (each ~3.4 GiB), dropping the replay's cache-hit rate to a
  # re-prefill cliff; 16384 holds all four (measured 0.96 hit, 17.24 turns/min).
  # prefill is ~14x faster with the M5 tensor-GEMM path (INK_NO_TENSOR off) and
  # ~2x with the register-epilogue hgemm (INK_NO_HGEMM off); these envs leak from
  # the calling shell and silently gut the fleet's prefill, so refuse to serve.
  if [ -n "${INK_NO_TENSOR:-}" ] || [ -n "${INK_NO_HGEMM:-}" ]; then
    echo "serve: INK_NO_TENSOR/INK_NO_HGEMM disable the M5 prefill path (measured ~14x/~2x slower); unset them and retry" >&2
    exit 1
  fi
  CACHE_MIB="${CACHE_MIB:-16384}"
  ARGS=(serve -m "$MODEL" --host "$HOST" --port "$PORT" --alias "$ALIAS"
        --alias "$OLD_ID" --alias "$LEGACY_ID"
        --lanes "$NP" -c "$CTX" --default-effort high --cache-mib "$CACHE_MIB")
  echo "serve: erisinky model=$MODEL lanes=$NP ctx=$CTX alias=$ALIAS cache=${CACHE_MIB}MiB"
  echo "serve: http://$HOST:$PORT/v1  log: $LOG"
  exec "$BIN" "${ARGS[@]}" "$@" > >(tee -a "$LOG") 2>&1
  ;;

mlx-serve)
  BIN="${MLX_SERVE_BIN:-$HOME/opt/mlx-serve/mlx-serve-macos-arm64/mlx-serve}"
  [ -x "$BIN" ] || BIN="$(command -v mlx-serve || true)"
  if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
    echo "serve: mlx-serve not found (see README, 'Install')" >&2
    exit 1
  fi
  MODEL="${MODEL:-$HOME/.mlx-serve/models/ddalcu/Qwen3.8-27B-MLX-Serve-4bit}"
  MTP="${MTP:-1}"
  # The prefix cache must hold every live session, or sessions evict each
  # other and re-prefill their whole transcript. A session at ~55k tokens is
  # ~4.8 GB here (KV + GDN snapshots), so 8 GB each leaves room to grow; the
  # shipped one-session budget (9.4 GB) measured 3.9 turns/min against 10.7.
  CACHE_MB="${CACHE_MB:-$(( NP * 8192 ))}"
  ARGS=(--model "$MODEL" --serve --host "$HOST" --port "$PORT"
        --ctx-size "$CTX" --max-concurrent "$NP"
        --prefix-cache-mem "${CACHE_MB}MB" --log-file "$LOG")
  if [ "$MTP" = "0" ]; then
    ARGS+=(--no-mtp --no-pld --no-drafter)
  fi
  echo "serve: mlx-serve model=$(basename "$MODEL") ctx=$CTX concurrent=$NP cache=${CACHE_MB}MB mtp=$MTP"
  echo "serve: http://$HOST:$PORT/v1  log: $LOG"
  exec "$BIN" "${ARGS[@]}" "$@"
  ;;

*)
  echo "serve: unknown ENGINE=$ENGINE (both | erisinky | splash | inkling | mlx-serve)" >&2
  exit 1
  ;;
esac
