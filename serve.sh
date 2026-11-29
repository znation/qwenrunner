#!/usr/bin/env bash
# serve.sh — launch llama-server for the local agent stack.
#
# DEFAULT: one Inkling 2 Mini IQ4_NL instance (ggml-org conversion, 17.6 GB,
# looped MoE — 24 physical layers, the middle 12 run 3x per token so a token
# makes 48 layer visits; 128 routed experts per layer, 8 active per visit).
# The experts (~14.7 GiB of the file) stay in RAM as mmap pages (-cmoe);
# everything else — attention, convolutions, loop controller, embeddings —
# follows the eGPU: with the 1070 attached, -ngl 99 puts it there
# (uncapped, drives no display; UNMEASURED — verify the load on first attach
# and drop to NGL=0 if it OOMs). Without the eGPU the dense (non-expert)
# weights go on the Vega (-dev Vulkan0 -ngl 99 -cmoe --no-op-offload -ub 64)
# with one 64k slot, plus the experts of up to two looped layers when the
# desktop leaves room (LOOP_LADDER): ~2.7-3.9 GiB of VRAM for the model,
# ~8.0 t/s generation / ~30 prompt with the Vega's DPM forced to high
# (RESULTS.md "Inkling 2 Mini: Vega clocks"), ~6 t/s at the default 'auto'.
# It falls back to pure CPU (-dev none, zero
# model VRAM, gaming-proof) with NGL=0, or when the desktop already holds too
# much VRAM at launch (VEGA_MODEL_MIB/VEGA_RESERVE_MIB): 5.4 t/s solo
# generation, 24.8 t/s prompt at 32k. No DSpark speculation: measured with
# draft PR #32218 and not a win here (RESULTS.md "Inkling 2 Mini: DSpark
# speculation"), so MTP is off on this path. The MoE expert cache (--moe-cache-mib, llama.cpp's own
# equivalent of Strata's expert cache) is wired up as MOE_CACHE_MIB but
# defaults to 0 — measured 3x SLOWER generation on this host (2.13 vs
# 6.13-6.46 t/s), because the Vega's expert matmuls lose to the CPU even
# with zero upload cost; see README "Inkling 2 Mini".
#
# PREVIOUS DEFAULT (selected automatically by MODEL): one
# Swift-1.5-Qwen3.8-Flash-Next IQ3_S instance served by disk
# spill (RESULTS.md "Disk-spill MoE"): the 83.74 GB of shards cannot fit in
# RAM+VRAM, so -cmoe keeps the 512 routed experts on the CPU as mmap pages
# and -ngl follows the eGPU: without it, -ngl 20 puts 20 layers' attention
# on the Vega (peak 3945 MiB system VRAM incl. desktop — fits the 5500 cap
# even at the heavy desktop baseline; under gaming guard.py kills the
# server, NGL=0 is the gaming-proof rung). With the eGPU attached, -ngl 80
# runs the non-expert weights on the 1070 alone
# (-dev CUDA0, uncapped, drives no display; the Vega stays desktop-only) for
# ~5.1 t/s generation — measured on the Vega-only path, unmeasured on the
# 1070. Measured -ngl 20: 4.14 t/s generation, 11.0 t/s
# prompt; prefill streams the whole file, so budget ~1 h per 32k tokens of
# fresh context. Context is RAM-bound, not VRAM-bound: KV is ~14.5 KiB per
# token, so CTX=65536 (~0.9 GiB) and CTX=131072 (~1.9 GiB) are safe — the
# cost is prefill time, not memory. No MTP (no Swift draft GGUF), no mmproj
# (none fetched). CTX=32768/NP=1 → one 32k slot.
#
# The previous default remains available and is selected automatically by
# MODEL:   MODEL=models/Qwen3.8-27B-UD-Q4_K_M.gguf ./serve.sh
# It runs one **Qwen3.8-27B** instance split across the GPUs and CPU, fitted
# by llama.cpp's own `--fit` with a `--fit-target` of
# `vram_total - fit-cap` on the display GPU, so the fit budget holds
# regardless of desktop drift. The device list depends on whether the
# Thunderbolt eGPU is attached:
#   * eGPU present: -dev CUDA0,Vulkan0 -sm layer — spread across the GTX 1070
#     (eGPU), the Vega 10 (built-in display GPU), and the CPU for the rest.
#   * eGPU absent:  -dev Vulkan0 -sm layer — the Vega 10 plus the CPU. --fit
#     offloads nothing on this path (see the block at FIT_ON); the Vega runs
#     only the MTP draft and the CPU runs all 66 trunk layers.
# The built-in display GPU always respects two guards, deliberately different:
# --fit packs the model into FIT_CAP (default 4600 MiB) via a -fitt margin of
# (vram_total - FIT_CAP), so the fit holds the budget regardless of desktop
# drift (it sees the desktop in `free`); guard.py only SIGKILLs at the higher
# CAP (default 5500 MiB). The 900 MiB gap is desktop-drift tolerance, not model
# headroom: the model footprint is fixed at load, so the gap is how far the
# desktop may grow after load before the guard fires. The eGPU drives no
# display, so it is not capped — only a small fit margin (FITT_CUDA, default
# 256 MiB) keeps it from filling the card. MTP speculation is on by default,
# its draft head on the Vega 10.
#
# RAM is the other hard limit and it is not VRAM: there is no swap, no cgroup
# limit and no systemd-oomd, so the kernel OOM killer is the only backstop and
# it takes the model. The CPU-side weights are the whole story — 15.7 GB of
# them at 128k — and where they live is set by LM (see the block at LM).
#
# Overridable via env:
#   MODEL ALIAS CTX NP PORT CAP FIT_CAP THREADS HOST
#   MMPROJ MMPROJ_OFFLOAD (0 = CPU vision encoder, 1 = GPU)
#   MTP MD DEVD NGLD DCTK DCTV DNMAX DPMIN
#   LM BATCH UBATCH CTK CTV FA
#   VEGA_MODEL_MIB VEGA_RESERVE_MIB LOOP_LADDER LOOP_LAYERS (Inkling path,
#           no eGPU: launch-time VRAM check that picks looped layers x ubatch
#           on the Vega, or pure CPU)
#   MOE_CACHE_MIB (Inkling path: hot-expert VRAM cache, MiB; 0 disables)
#   EFFORT (Inkling path: default reasoning_effort for the chat template;
#           default low; clients override per request)
#   SPS (Inkling path: slot-prompt-similarity threshold; default 0.95 —
#           refuse broken partial prompt-cache reuse, keep warm slots per
#           agent; 0.1 = upstream default, 0 disables matching)
#   FITT_CUDA (eGPU fit margin, MiB)
#   MIN_AVAIL (RAM floor handed to guard.py, MiB; default 2048)
#   NEED_MIB (pre-flight MemAvailable requirement, MiB; default MIN_AVAIL+16384)
#   NGL=/TS= — explicit layer count / tensor split; turns --fit off (llama.cpp
#              aborts rather than honour either).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$ROOT/tools/local/usr/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT/build/bin:$ROOT/tools/local/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

MODEL="${MODEL:-$ROOT/models/Inkling-2-Mini-IQ4_NL.gguf}"
# Disk-spill MoE path (RESULTS.md "Disk-spill MoE"): the Swift IQ3_S shards are
# 83.74 GB — far over RAM+VRAM — so the experts stay on the CPU as mmap pages
# (-cmoe) and stream from the NVMe. That path disables the 27B machinery below:
# --fit counts the host expert buffer as device memory and converges to 0
# layers, there is no Swift MTP draft GGUF, and no Swift vision projector is
# fetched. Measured: 5.0-5.2 t/s generation, 15.3 t/s prompt (5240-token
# prefill ~6 min), peak system VRAM 5699-6329 MiB at -ub 512/256 — hence the
# raised CAP (5500 kills it; -ub/-b/-c reductions do not move the peak).
INKLING=0
case "$(basename "$MODEL")" in
    Swift*) SPILL=1 ;;
    Inkling*) SPILL=0 INKLING=1 ;;
    *)      SPILL=0 ;;
esac
if [ "$SPILL" = 1 ]; then
    ALIAS="${ALIAS:-Swift-1.5-Qwen3.8-Flash-Next}"
    MMPROJ="${MMPROJ:-}"
    MTP="${MTP:-0}"
    CTX="${CTX:-32768}"
    NP="${NP:-1}"
    CAP="${CAP:-5500}"
    UBATCH="${UBATCH:-256}"
fi
if [ "$INKLING" = 1 ]; then
    ALIAS="${ALIAS:-Inkling-2-Mini}"
    MMPROJ="${MMPROJ:-$ROOT/models/mmproj-Inkling-2-Mini-BF16.gguf}"
    # DSpark speculation (RESULTS.md "Inkling 2 Mini: DSpark"): lossless,
    # measured 9.5-10.9 t/s decode vs 9.27 fused-no-spec / 5.6 stock-no-spec;
    # acceptance 0.61-0.86, mean 2.8-3.5 drafted tokens per verify. The
    # drafter is 0.4 GB on the Vega. MTP=0 disables.
    MTP="${MTP:-1}"
    SPEC_TYPE="${SPEC_TYPE:-draft-dspark}"
    MD="${MD:-$ROOT/models/dspark-Inkling-2-Mini-Q8_0.gguf}"
    # Drafter weights on the CPU (NGLD=0): on the GPU they cost ~+1500 MiB
    # device-side and breach the 5500 cap under guard; on the CPU the device
    # cost is only the DFlash feature buffers + draft KV (~+480 MiB) and
    # decode measures 10.2 vs 12.8 t/s at GPU placement — which does not fit.
    NGLD="${NGLD:-0}"
    DNMAX="${DNMAX:-3}"
    DPMIN="${DPMIN:-0.00}"
    # REQUIREMENT: at least 64k context per agent (see README "Inkling 2
    # Mini"). Shipped: TWO 64k slots (CTX=131072 NP=2) — measured ~3410 MiB
    # of the Vega at -ub 64 (verified live under guard: 3410 + 946 desktop
    # = ~4356 MiB, inside the 5500 cap; append-only turn on a 64k slot: 11
    # tokens / 0.9 s). Caveat: at the HEAVY desktop baseline (2188 MiB
    # drift) the total ~5598 MiB breaches the cap and guard.py kills the
    # server — CTX=65536 NP=1 (~2741 MiB) is the gaming-proof rung, same
    # structure as the Swift spill path's NGL rungs.
    #
    # Prompt cache (RESULTS.md "Inkling 2 Mini: prompt cache"): measured on
    # this arch, ONLY exact-continuation reuse works — any request that
    # diverges before the end of a slot's cached sequence re-prefills the
    # whole prompt (f_keep 0.79 logged, then all 4719 tokens processed;
    # unchanged by --cache-reuse [disabled under mmproj], by dropping the
    # mmproj, or by --swa-full). Append-only turns (how pi/omp actually
    # talk) measure 9-11 tokens / ~1 s of prefill instead of ~200-255 s.
    # -sps 0.95 refuses those broken partial matches: with two slots, a
    # divergent request (a second agent's first turn) falls through to the
    # EMPTY slot instead of evicting the warm one, so each agent keeps a
    # warm slot and worker switches are near-free. With the upstream
    # default (0.1) the selector chases the 0.79 LCP match and re-prefills
    # on every turn even at np2 (measured). SPS=0 restores it.
    CTX="${CTX:-131072}"
    NP="${NP:-2}"
    SPS="${SPS:-0.95}"
fi
# The name the API advertises (/v1/models). Without it llama-server reports the
# .gguf path, so a client's model id becomes the path. The alias gives both
# clients one stable id to refer to.
ALIAS="${ALIAS:-Qwen3.8-27B}"
# Vision: Qwen3.8-27B is a VL-class model — the text GGUF carries no vision
# encoder; it ships in a separate projector (mmproj). Served on the CPU by
# default (MMPROJ_OFFLOAD=1 moves it to the GPU) so text-only input stays
# entirely on the GPU and only image input pays the CPU encode. Fetched by
# scripts/dl_smaller.sh.
MMPROJ="${MMPROJ:-$ROOT/models/mmproj-Qwen3.8-27B-F16.gguf}"
if [ "$SPILL" = 1 ]; then
    # no Swift vision projector is fetched; MMPROJ=<path> adds one explicitly
    MMPROJ=""
fi
MMPROJ_OFFLOAD="${MMPROJ_OFFLOAD:-0}"
# CTX is the *pool*, and llama-server divides it by NP: the default 131072 with
# NP=2 is 65536 per slot, which is what a client actually gets and what its
# contextWindow must say. q4_0 KV plus flash attention keep the 128k pool at
# ~2.4 GB, which the layer count pays for by offloading layers to CPU. Raise
# CTX to buy depth back (CTX = NP * the slot size you want) — at the cost of
# layers — or lower it to buy layers back if generation speed matters more.
CTX="${CTX:-131072}"
# Re-measured on the shipped 0/66-layer path (-ngl 0, -lm mmap, depth 0):
# 8 -> 42.72 pp / 1.40 tg, 12 -> 41.93 / 1.54, 16 -> 35.08 / 0.90. All-CPU does
# not change the conclusion the split reached: 4-12 are equivalent, 16 is worse.
THREADS="${THREADS:-8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
# Two guards, deliberately different (see the header): --fit packs the model
# into FIT_CAP, guard.py only kills at CAP. The gap is desktop-drift tolerance
# after load, not model headroom (the footprint is fixed at load).
FIT_CAP="${FIT_CAP:-4600}"
CAP="${CAP:-5500}"
# Margin to leave free on the eGPU; the fit's own default is 1024 MiB, which
# costs a layer or two. The eGPU is not the display GPU, so 256 is enough.
FITT_CUDA="${FITT_CUDA:-256}"
# MoE expert cache (Inkling path, eGPU only): VRAM set aside to hold the
# most-used routed experts while the full expert set lives in RAM (-cmoe,
# mmap). Cache hits run on the GPU; misses upload from RAM over PCIe.
# MEASURED, LOSES on this host: at -ngl 99 on the Vega, cache 1024 MiB gives
# 2.13 t/s generation against 6.13-6.46 without it — 3x slower — and the
# result holds with the host experts pinned (-lm none) and with
# --moe-cache-cpu-share 1.0. The bottleneck is not the upload: the Vega's
# own expert-matmul throughput is below what the 8-thread CPU delivers, so
# moving the hits onto the GPU costs more than the saved uploads win. Same
# conclusion as the Swift spill path (RESULTS.md "Disk-spill MoE": "The MoE
# expert cache hurts on this host"). Default 0 (disabled); MOE_CACHE_MIB=
# re-enables it for experiments, and it is the right lever on a GPU whose
# expert matmuls outpace the CPU.
MOE_CACHE_MIB="${MOE_CACHE_MIB:-0}"
# Default reasoning effort handed to the Inkling chat template when the
# client does not send one (server-side --reasoning-effort). The template's
# own default is 'high' (0.9), which on this box means short max_tokens
# budgets can end entirely inside thinking and return empty content —
# measured on the shipped default. 'low' (0.2) keeps the thinking trace
# short; clients can still set reasoning_effort per request to override.
EFFORT="${EFFORT:-low}"

# MTP speculation is ON by default and its draft head runs on the Vega 10, not
# the CPU: measured +38 % generation over the shipped CPU-draft default at 128k
# (6.224 vs 4.509 t/s at depth 5246) and +6 % prompt, or +34 % against the CPU
# draft at the same -ngl 28 (4.640). The MTP block's forward pass is serial with
# the target's, so with 26+ offloaded trunk layers the CPU is the bottleneck;
# the 1070 has no room for the draft, the Vega does.
# -ngld 99 (not 1) is deliberate: the draft declares nextn_predict_layers = 1,
# and offloading only that layer still leaves the draft's output projection on
# the CPU — a 151k x 5120 matmul per draft step. A count above the layer count
# moves the non-repeating tensors too: measured +10 % generation (5.66 -> 6.22
# t/s) for +234 MiB of the display GPU (client 3151 -> 3384), 2/2 interleaved.
# -ctkd/-ctvd q4_0 is not optional at 128k: the draft's own f16 KV is ~537 MiB
# at 131072 tokens and q4_0 cuts that to ~134 MiB. `-devd` must name a device
# from -dev; the default (follow -dev) would put the draft's share on the 1070.
# The chain length and early-stop (DNMAX/DPMIN below) are the one part of this
# that upstream's defaults get wrong for this host — see the block at DNMAX.
MTP="${MTP:-1}"
SPEC_TYPE="${SPEC_TYPE:-draft-mtp}"
MD="${MD:-$ROOT/models/mtp-Qwen3.8-27B-Q4_0.gguf}"
DEVD="${DEVD:-Vulkan0}"
NGLD="${NGLD:-99}"
DCTK="${DCTK:-q4_0}"
DCTV="${DCTV:-q4_0}"
# The MTP draft *chain* is the one knob left on the speculation path, and
# llama.cpp's defaults are a compromise that costs this host a lot: -n-max 3 and
# -p-min 0.00 mean the chain stops on length, never on confidence. Measured
# (results/draft_chain*.jsonl, 2 interleaved reps each, bg_cpu_pct <= 10):
#
#   arm                     feature-list (46/48 accepted)  mid-doc (32/90)
#   -n-max 3 (upstream)     5.98 t/s                        3.41-3.67 t/s
#   -n-max 6                7.05                           2.64
#   -n-max 6 -p-min 0.5     7.08 / 7.21                    3.63
#   -n-max 14 -p-min 0.5    7.71 / 7.76                    not measured
#
# So 6 + p-min 0.5 is a strict win — +18 % where drafts land, no loss where
# they do not — and 14 is worth +29-45 % on high-acceptance content at -13 % on
# low. p-min is NOT a good acceptance proxy (on the 26 %-acceptance prompt it
# still drafted 110 tokens for 38 accepted), so the chain length, not p-min, is
# what has to be chosen for the content. 6 is the safe default; raise DNMAX for
# a workload known to be high-acceptance, and MTP=0 disables speculation
# outright. Neither flag changes the output: greedy drafting plus target
# verification is exactly target-greedy decoding.
DNMAX="${DNMAX:-6}"
DPMIN="${DPMIN:-0.5}"

# NP=2 is the measured ceiling on both paths. Without the eGPU a second slot
# buys total throughput — 1.02 -> 1.47/1.52 t/s generation on prose, each stream
# down to ~0.8 of solo (results/cpu_concurrency.jsonl) — where the split
# measured slots as fairness only (91.4 s serialised vs 100.0 s concurrent).
# -np 4 is worse on both axes (total 1.67 vs 1.97, per stream 0.42 vs 0.98,
# prefill 7-9 vs 33 t/s) for half the slot, so do not raise NP to add sessions:
# a third session round-trips through two slots and resumes from the host prompt
# cache in ~5 s instead of a ~60 s re-prefill (results/cpu_rotation.jsonl).
NP="${NP:-2}"
CTX_SLOT=$(( CTX / NP ))
if [ $(( CTX % NP )) -ne 0 ]; then
    echo "serve: WARNING CTX=$CTX is not a multiple of NP=$NP; slots get ${CTX_SLOT}" >&2
fi

# Detect the eGPU: /dev/nvidia0 exists only once the proprietary driver has
# bound the card, so this is an instant check (no nvidia-smi spawn). The CUDA0
# backend must also be built.
EGPU=0
if [ -c /dev/nvidia0 ] && [ -x "$ROOT/build/bin/llama-bench" ] \
   && "$ROOT/build/bin/llama-bench" --list-devices 2>/dev/null | grep -q '^  CUDA0:'; then
    EGPU=1
fi
if ! "$ROOT/build/bin/llama-bench" --list-devices 2>/dev/null | grep -q '^  Vulkan0:'; then
    echo "serve: no Vulkan0 backend (the Vega 10 display GPU) is built." >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "serve: missing $MODEL" >&2
    if [ "$SPILL" = 1 ]; then
        echo "serve: fetch the Swift IQ3_S shards into models/iq3s/ (see README 'Disk-spill MoE')" >&2
    elif [ "$INKLING" = 1 ]; then
        echo "serve: fetch Inkling-2-Mini-IQ4_NL.gguf into models/ (see README 'Inkling 2 Mini')" >&2
    else
        echo "serve: fetch the Qwen3.8-27B GGUF into models/ (see README)" >&2
    fi
    exit 1
fi
if [ -n "$MMPROJ" ] && [ ! -f "$MMPROJ" ]; then
    echo "serve: missing vision projector $MMPROJ" >&2
    echo "serve: run ./scripts/dl_smaller.sh to fetch it, or set MMPROJ= to serve text-only" >&2
    exit 1
fi
if [ "$MTP" = 1 ] && [ ! -f "$MD" ]; then
    echo "serve: missing MTP draft $MD" >&2
    echo "serve: set MTP=0 to disable speculation, or fetch the draft model" >&2
    exit 1
fi

if [ "$EGPU" = 1 ]; then
    if [ "$SPILL" = 1 ] || [ "$INKLING" = 1 ]; then
        # Spill and Inkling paths: the Vega is desktop-only by design, so any
        # GPU layers (NGL=) must land on the eGPU alone — never on the display GPU.
        DEV="CUDA0"
    else
        DEV="CUDA0,Vulkan0"
    fi
else
    if [ "$INKLING" = 1 ]; then
        # Dense weights on the Vega, experts on the CPU (RESULTS.md "Inkling 2
        # Mini: dense weights on the Vega"). --no-op-offload (FIT_ARGS below) is
        # what makes it fit: without it the looped graph reserves a 7-8 GiB
        # Vulkan0 compute buffer and guard.py kills it at load.
        #
        # Footprint: dense weights 1264, +547 per looped layer's experts, KV/RS 61 per slot + 9 per 1k of pool,
        # compute buffer 13 per ubatch token at 64k per slot (proportional to
        # slot size), +40 slack. Fitted to llama-fit-params and checked against
        # measured runs: np2/64k/ub64 2397, np1/64k/ub64 2741 (np1/64k/ub128
        # would be ~3600). Text model only: MMPROJ_OFFLOAD=1 is not counted.
        # The reserve is room
        # for the desktop to grow after launch; with less than that, or NGL=0,
        # run pure CPU (zero model VRAM, gaming-proof). This is checked at
        # launch only: if the desktop grows past CAP later, guard.py kills the
        # server, and relaunching picks the CPU rung.
        #
        # Looped-layer experts: LOOP_LAYERS of the looped core's layers
        # (blk 6, 7, ...; each is visited 3x per token) also keep their
        # experts on the Vega, 547 MiB each. The launch takes the first rung
        # of LOOP_LADDER (layers:ubatch, fastest first) that fits; at forced
        # high Vega clocks 2:64 measured 8.0 gen / 31.7 prompt t/s, 2:32
        # 8.0 / 28.5, 1:64 7.8 / 29.8, 0:64 7.6 / 28.7 (RESULTS.md "Inkling 2
        # Mini: Vega clocks"). LOOP_LAYERS= / UBATCH= pin the rung;
        # VEGA_MODEL_MIB= replaces the footprint estimate.
        VEGA_RESERVE_MIB="${VEGA_RESERVE_MIB:-600}"
        VEGA_USED=$(python3 -c "import sys; sys.path.insert(0, '$ROOT/scripts'); import guard; print(int(guard.vram_used_mib()))" 2>/dev/null || true)
        LOOP_LADDER="${LOOP_LADDER:-2:64 2:32 1:64 0:64 0:32}"
        DEV="none"
        if [ "${NGL:-99}" = 0 ]; then
            :
        elif [ -z "$VEGA_USED" ]; then
            echo "serve: WARNING cannot read display VRAM — falling back to pure CPU" >&2
        else
            for rung in $LOOP_LADDER; do
                l="${rung%%:*}" u="${rung##*:}"
                [ -n "${LOOP_LAYERS:-}" ] && [ "$l" != "$LOOP_LAYERS" ] && continue
                [ -n "${UBATCH:-}" ] && [ "$u" != "$UBATCH" ] && continue
                # DSpark adds device memory even with the drafter weights on
                # the CPU (-ngld 0): DFlash target-feature buffers + draft KV
                # measured ~+480 MiB at CTX=131072 (peak 4879 vs ~4400
                # no-spec); with the drafter on the GPU it is ~+1500 and does
                # not fit under the cap — NGLD=0 is the shipped default.
                DRAFT_MIB=0
                if [ "$MTP" = 1 ] && [ "$SPEC_TYPE" = draft-dspark ]; then
                    DRAFT_MIB=480
                    [ "${NGLD:-0}" != 0 ] && DRAFT_MIB=1500
                fi
                m="${VEGA_MODEL_MIB:-$(( 1264 + 61*NP + 9*CTX/1024 + 13*u*CTX_SLOT/65536 + 40 + 547*l + DRAFT_MIB ))}"
                if [ $(( VEGA_USED + m + VEGA_RESERVE_MIB )) -le "$CAP" ]; then
                    DEV="Vulkan0" INK_LOOP="$l" INK_UB="$u" INK_MIB="$m"
                    break
                fi
            done
            if [ "$DEV" = none ]; then
                echo "serve: desktop holds ${VEGA_USED} MiB of VRAM; no rung of '${LOOP_LADDER}'${LOOP_LAYERS:+ with LOOP_LAYERS=$LOOP_LAYERS}${UBATCH:+ with UBATCH=$UBATCH} fits with the ${VEGA_RESERVE_MIB} MiB reserve under cap ${CAP} — falling back to pure CPU" >&2
            fi
        fi
    else
        DEV="Vulkan0"
    fi
fi

# --fit derives -ngl and the tensor split from live free VRAM per device. The
# display GPU's margin is (vram_total - FIT_CAP), which is baseline-independent
# because the fit sees the desktop's usage in `free`; the eGPU (if present) only
# needs the small FITT_CUDA margin. No -ngl/-ts anywhere by default: the fit
# aborts if either is set.
VEGA_MARGIN=$(python3 -c "import sys; sys.path.insert(0, '$ROOT/scripts'); import guard; print(int(guard.vram_total_mib() - $FIT_CAP))" 2>/dev/null || true)
if [ -z "${VEGA_MARGIN:-}" ] || [ "$VEGA_MARGIN" -lt 256 ]; then
    echo "serve: WARNING could not derive the display --fit margin (vram_total - fit_cap); using 256 MiB" >&2
    VEGA_MARGIN=256
fi

# The no-eGPU path cannot fit, and this is a llama.cpp limitation rather than a
# tuning choice. With a single device, llama.cpp allocates the CPU-side weights
# in the Vulkan *host* buffer type — GTT, which is system RAM — and the fit
# counts that buffer as device memory. It therefore starts from "projected to
# use 20695 MiB of device memory vs. 4242 MiB of free device memory", walks
# n_layer down 4-3-2-1, and settles on 0: `offloaded 0/66 layers to GPU`, with
# `Vulkan_Host model buffer size = 15692 MiB`. The Vega runs only the MTP draft;
# the CPU runs all 66 trunk layers. Measured at 128k and at 32k, both 0/66.
#
# Pinning -ngl does offload layers, but the budget is thin: at 128k with MTP on,
# each layer costs ~360 MiB of system VRAM and the fixed cost (compute buffers,
# draft, KV/RS shares) is ~2000 MiB, so the FIT_CAP=4600 budget buys ~2 layers
# and the 5500 MiB kill threshold ~4. Measured, full flag set, 128k, one
# completion each:
#
#   arm      offloaded   peak system VRAM   MemAvailable drop (dio)
#   --fit       0/66          3857 MiB            22.8 GB
#   -ngl 2      2/66          4579 MiB            21.2 GB
#   -ngl 4      4/66          5301 MiB            20.4 GB
#   -ngl 6      6/66          5876 MiB  (over cap) 19.8 GB
#
# So the pin is left off: 2 layers is ~1 % of the model and the rungs that
# matter breach the cap. NGL= pins it anyway if a workload wants the layers.
# Re-measured on the Vega-only path with a desktop holding ~4.1 GB of the Vega:
# NGL=2 is killed at load (system peak 5774.9 MiB, exit -9) against --fit's
# 5190.4 MiB, so the pin is not merely marginal here, it does not fit. Only a
# desktop down near ~1.5 GB would leave room, and what those layers are worth
# with the trunk fully on the CPU has not been measured.
FIT_ON=1
FIT_ARGS=(--fit on)
if [ "$SPILL" = 1 ]; then
    # Disk-spill path: --fit cannot be used (it counts the host expert buffer
    # as device memory and converges to 0 layers), and the default here is
    # -ngl 0 — pure CPU inference, measured in RESULTS.md "The -ngl ladder":
    # the model then holds zero VRAM (idle = desktop alone), the ~650 MiB
    # depth-growth step the -ngl 99 config showed during deep prefill
    # disappears, and the display GPU — including under gaming — is untouched.
    # Cost: 3.38 vs 5.08 t/s generation and 9.8 vs 15.3 t/s prompt. NGL=
    # restores GPU layers (80/60 keep the speed, ~5.1 t/s, but peak ~5.7 GiB
    # of system VRAM and only fit a light desktop under the cap).
    FIT_ON=0
    # Default -ngl follows the eGPU: without it, 20 layers on the Vega —
    # measured +22 % generation over pure CPU (4.14 vs 3.38 t/s) at a peak
    # of 3945 MiB system VRAM incl. the desktop, which fits the 5500 cap
    # even at the heavy desktop baseline (2188 MiB) with the ~650 MiB
    # first-deep-request growth step and 150 MiB transient budgeted in.
    # Under gaming (desktop > ~2.5 GiB) it breaches and guard.py kills the
    # server — NGL=0 is the gaming-proof rung. With the eGPU attached, 80
    # layers on the 1070 alone (-dev CUDA0, uncapped, drives no display)
    # for ~5.1 t/s — measured on the Vega-only path, unmeasured on the
    # 1070 (verify on first attach). NGL= overrides both.
    SPILL_NGL=20
    [ "$EGPU" = 1 ] && SPILL_NGL=80
    FIT_ARGS=(-ngl "$SPILL_NGL" -cmoe --fit off)
    if [ -n "${NGL:-}" ]; then
        FIT_ARGS=(-ngl "$NGL" -cmoe --fit off)
    fi
elif [ "$INKLING" = 1 ]; then
    # Inkling path: -cmoe keeps all 24 layers' routed experts (128 per layer,
    # 8 active per visit) in RAM as mmap pages. --jinja is required: the
    # model's chat template carries the reasoning_effort system message and
    # the image tokens; the legacy template path does not know this
    # architecture. NGL= overrides the layer count.
    #
    # eGPU: -ngl 99 puts everything but the experts on the 1070 and
    # --moe-cache-mib adds the hot-expert VRAM cache (MOE_CACHE_MIB, 0
    # disables). UNMEASURED on the 1070 — the Vulkan reservation analysis
    # above does not transfer to CUDA, but the compute buffer measured 7-8 GiB
    # on the Vega against the 1070's 8192 MiB, so verify on first attach and
    # drop to NGL=0 if the load OOMs.
    #
    # No eGPU: dense weights on the Vega or, as the fallback, pure CPU (DEV
    # block above). The micro-batch and the slot size set the Vulkan compute
    # buffer, so -ub stays 64. The MoE cache loses on the Vega, so it is omitted.
    FIT_ON=0
    if [ "$EGPU" = 1 ]; then
        FIT_ARGS=(-ngl "${NGL:-99}" -cmoe --moe-cache-mib "$MOE_CACHE_MIB" --fit off --jinja --reasoning-effort "$EFFORT" -sps "$SPS")
    elif [ "$DEV" = "Vulkan0" ]; then
        # -ot must precede -cmoe: the first matching override wins.
        FIT_ARGS=(-ngl "${NGL:-99}")
        if [ "$INK_LOOP" -gt 0 ]; then
            FIT_ARGS+=(-ot "blk\.($(seq -s '|' 6 $(( 5 + INK_LOOP ))))\.ffn_.*_exps=Vulkan0")
        fi
        FIT_ARGS+=(-cmoe --no-op-offload --fit off --jinja --reasoning-effort "$EFFORT" -sps "$SPS")
        UBATCH="$INK_UB"
    else
        FIT_ARGS=(-ngl 0 -cmoe --fit off --jinja --reasoning-effort "$EFFORT" -sps "$SPS")
    fi
elif [ "$EGPU" = 1 ]; then
    FIT_ARGS+=( -fitt "$FITT_CUDA,$VEGA_MARGIN")
else
    FIT_ARGS+=( -fitt "$VEGA_MARGIN")
fi

# NGL=/TS= override: llama.cpp's fit aborts rather than honour an explicit
# -ngl/-ts, so setting either turns --fit off and pins the layer count.
# (The spill and Inkling paths handled NGL above and must keep -cmoe, so
# they skip this.)
if [ "$SPILL" = 0 ] && [ "$INKLING" = 0 ] && { [ -n "${NGL:-}" ] || [ -n "${TS:-}" ]; }; then
    FIT_ON=0
    FIT_ARGS=()
    [ -n "${NGL:-}" ] && FIT_ARGS+=( -ngl "$NGL")
    [ -n "${TS:-}" ] && FIT_ARGS+=( -ts "$TS")
fi

# Load mode decides where the CPU-side weights live, and that decides whether
# the box survives. `dio` reads them with O_DIRECT into the Vulkan *host* buffer
# type — GTT, system RAM the GPU can address — which is unreclaimable and
# unswappable (swap is 0). `mmap` leaves them as a file-backed mapping, which
# the kernel can evict and re-read. Measured at 128k, Q4_K_M, --fit, full flag
# set, two interleaved reps each, 5189-token prompt:
#
#   -lm    prompt t/s   gen t/s   peak GTT   MemAvailable drop
#   dio    46.10/46.12  1.11/1.08  16.8 GB    22.7/22.9 GB
#   mmap   36.15/36.38  1.22/1.17   0.44 GB    7.0/6.6 GB
#
# So mmap costs ~21 % prompt and buys ~16 GB of RAM — the difference between a
# 5 GB margin and a 21 GB one on a 39 GiB box whose desktop already holds ~11 GB.
# That margin is why it is the default: the kernel OOM killer is the only
# backstop here, and it takes the model. Generation is unaffected (mmap is
# marginally ahead). LM=dio restores the prompt throughput when RAM is free.
#
# The earlier "dio is ~40x lighter in RSS" reading was an artefact of measuring
# RSS, which cannot see GTT: at -ngl 10 dio shows RSS 2.6 GB against a 15.9 GB
# MemAvailable drop. Budget RAM from MemAvailable, never from RSS.
LM="${LM:-mmap}"
# Measured at depth 4096: the llama-server default 2048/512 is fastest on prompt.
# -ub 2048 is another 12 % of prompt throughput at -ngl 0, and unusable: the
# micro-batch also sizes the draft's buffers, which live on the Vega, so the
# guarded peak went to 5649 MiB of the 5500 cap and the run was killed
# (client 2650.7 vs 2095.7 MiB at 512). -ub 1024 measures 63.60 vs 63.85 t/s.
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-512}"
# Measured: KV dtype is free at depth 0 and worth ~9.6 % generation at depth
# 8192; at 128k a quantized cache is mandatory (~8.6 GB f16 vs ~2.4 GB q4_0).
# A quantized V cache REQUIRES flash attention.
CTK="${CTK:-q4_0}"
CTV="${CTV:-q4_0}"
FA="${FA:-on}"

mkdir -p "$ROOT/logs"

echo "serve: model=$(basename "$MODEL") alias=$ALIAS dev=$DEV ctx=$CTX (${CTX_SLOT}/slot x $NP) threads=$THREADS"
if [ "$EGPU" = 1 ]; then
    if [ "$SPILL" = 1 ]; then
        echo "serve: eGPU present — spill path uses CUDA0 (1070) only; the Vega stays desktop-only"
    else
        echo "serve: eGPU present — split across CUDA0 (1070) + Vulkan0 (Vega) + CPU"
    fi
elif [ "$DEV" = "none" ]; then
    echo "serve: no eGPU — pure CPU, the Vega stays desktop-only"
else
    echo "serve: no eGPU — split across Vulkan0 (Vega) + CPU"
fi
if [ "$FIT_ON" = 1 ]; then
    if [ "$EGPU" = 1 ]; then
        echo "serve: --fit on, margins ${FITT_CUDA},${VEGA_MARGIN} MiB (fit-cap=${FIT_CAP}MiB) cap=${CAP}MiB"
    else
        echo "serve: --fit on, margin ${VEGA_MARGIN} MiB (fit-cap=${FIT_CAP}MiB) cap=${CAP}MiB — no eGPU, fits 0 layers"
    fi
else
    if [ "$SPILL" = 1 ]; then
        echo "serve: --fit off: -ngl ${NGL:-$SPILL_NGL} -cmoe (spill path)"
    elif [ "$INKLING" = 1 ]; then
        if [ "$EGPU" = 1 ]; then
            echo "serve: --fit off: -ngl ${NGL:-99} -cmoe --moe-cache-mib ${MOE_CACHE_MIB} (Inkling path, eGPU)"
        elif [ "$DEV" = "Vulkan0" ]; then
            echo "serve: --fit off: ${FIT_ARGS[*]:0:4} -ub ${UBATCH} (Inkling path: dense weights + ${INK_LOOP} looped layers' experts on the Vega, ~${INK_MIB} MiB; desktop ${VEGA_USED} MiB, cap ${CAP})"
            if [ "$(cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null)" != high ]; then
                echo "serve: note: Vega DPM is not 'high' — generation is ~6 t/s instead of ~8 (RESULTS.md \"Inkling 2 Mini: Vega clocks\")"
            fi
        else
            echo "serve: --fit off: -dev none -ngl 0 -cmoe (Inkling path, pure CPU)"
        fi
    else
        echo "serve: --fit off (NGL=/TS= set): -ngl ${NGL:-auto} -ts ${TS:-auto}"
    fi
fi
if [ "$SPILL" = 1 ]; then
    echo "serve: disk-spill MoE — experts on CPU (mmap, -cmoe), streamed from NVMe; cap=${CAP}MiB"
fi
if [ "$INKLING" = 1 ]; then
    echo "serve: Inkling MoE — experts on CPU (mmap, -cmoe); hot-expert VRAM cache ${MOE_CACHE_MIB} MiB (eGPU only); reasoning_effort=${EFFORT}; slot-similarity=${SPS}; cap=${CAP}MiB"
fi
if [ "$MTP" = 1 ]; then
    echo "serve: mtp=on type=$SPEC_TYPE draft=$(basename "$MD") devd=$DEVD ngld=$NGLD ctkd=$DCTK ctvd=$DCTV n-max=$DNMAX p-min=$DPMIN"
else
    echo "serve: mtp=off"
fi
if [ -n "$MMPROJ" ]; then
    echo "serve: mmproj=$(basename "$MMPROJ") offload=$([ "$MMPROJ_OFFLOAD" = 1 ] && echo GPU || echo CPU)"
fi
echo "serve: http://$HOST:$PORT  log: $ROOT/logs/serve.log"

# RAM pre-flight. The kernel OOM killer is the only backstop on this box: no
# swap, no cgroup limit, no systemd-oomd. A load that cannot fit is better
# refused here than discovered two minutes into a 16 GB read — and the weights
# are GTT or page cache, neither of which RSS sees, so MemAvailable is the only
# honest number. Measured cost of the shipped config at 128k, full flag set:
# 6.6 GB with mmap, 22.8 GB with dio. MIN_AVAIL is the floor guard.py enforces
# while running; the pre-flight wants the same headroom on top of the load.
MIN_AVAIL="${MIN_AVAIL:-2048}"
case "$LM" in
    mmap|auto) LOAD_MIB=8192  ;;
    *)         LOAD_MIB=24576 ;;
esac
NEED_MIB="${NEED_MIB:-$(( MIN_AVAIL + LOAD_MIB ))}"
AVAIL_MIB=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
if [ -n "${AVAIL_MIB:-}" ] && [ "$AVAIL_MIB" -lt "$NEED_MIB" ]; then
    echo "serve: refusing to start — MemAvailable ${AVAIL_MIB} MiB < ${NEED_MIB} MiB needed" >&2
    echo "serve: close applications or lower CTX/NP; NEED_MIB= overrides the estimate" >&2
    exit 1
fi
echo "serve: MemAvailable ${AVAIL_MIB} MiB (need ${NEED_MIB} MiB, floor ${MIN_AVAIL} MiB)"

MTP_ARGS=()
if [ "$MTP" = 1 ]; then
    MTP_ARGS=(--spec-type "$SPEC_TYPE" -md "$MD" -devd "$DEVD" -ngld "$NGLD"
              -ctkd "$DCTK" -ctvd "$DCTV"
              --spec-draft-n-max "$DNMAX" --spec-draft-p-min "$DPMIN")
fi

MM_ARGS=()
if [ -n "$MMPROJ" ]; then
    if [ "$MMPROJ_OFFLOAD" = 1 ]; then
        MM_ARGS=(--mmproj "$MMPROJ" --mmproj-offload)
    else
        MM_ARGS=(--mmproj "$MMPROJ" --no-mmproj-offload)
    fi
fi

exec python3 "$ROOT/scripts/guard.py" --cap-mib "$CAP" --min-avail-mib "$MIN_AVAIL" \
    --label serve \
    --log "$ROOT/logs/serve.log" -- \
    "$ROOT/build/bin/llama-server" \
    -m "$MODEL" -a "$ALIAS" -c "$CTX" -t "$THREADS" -np "$NP" \
    -dev "$DEV" -sm layer "${FIT_ARGS[@]}" \
    -lm "$LM" -b "$BATCH" -ub "$UBATCH" \
    -ctk "$CTK" -ctv "$CTV" -fa "$FA" \
    "${MTP_ARGS[@]}" "${MM_ARGS[@]}" \
    --host "$HOST" --port "$PORT" "$@"
