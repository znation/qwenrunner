# qwenrunner — Qwen4-35B-A3B at 128k on a 16 GB M1 Pro

A local inference stack for **this Mac: M1 Pro, 16 GB unified memory, 16-core
GPU**. `./serve.sh` runs **Qwen4-35B-A3B with a 128k context limit** (Unsloth
UD-IQ1_M) on **oMLX with Splash M1 as its engine**, under a guard that kills the
server before the Mac freezes.

| | |
|---|---|
| **Qwen4-35B-A3B, 128k, two requests at once** | `./serve.sh` — the default, this section |
| Inkling 2 Mini, 2 × 64k | `./serve_inkling.sh` — [an earlier default](#inkling-2-mini-64kslot-an-earlier-default), below |
| Qwen3.8-27B, 128k | [`qwen3.8-27b/`](qwen3.8-27b/README.md) — self-contained |

Run one at a time: each needs most of the 16 GB. The llama.cpp setup that was the
default until 2026-12-28 is `serve.sh` at commit `7c30cb8`.

## Result

One recorded 28-turn coding session, 8.5k to 58.7k tokens, replayed turn by turn
with the same weights. One run each, Low Power Mode recorded as **off**
(2026-12-27 and 28).

| | llama.cpp, before | oMLX + Splash, 9 GB, two slots |
|---|---:|---:|
| whole session | 1166 s | **253 s** |
| first reply starts after | 93 s | 18 s |
| later replies, typical / longest | 23 / 64 s | 3.8 / 9.8 s |
| reading / writing, tokens/s | 71 / 16.5 | 432 / 51 |
| peak wired memory | 10.3 GiB | 10.6 GiB |
| free memory, lowest | 17 % | 18 % |

A conversation grown to 126,215 tokens (one slot, 9 GB) recalled 8 of 8 hidden
numbers, reading at 454-511 tokens/s. Every run is in [`RESULTS.md`](RESULTS.md).

## Install

1. [oMLX](https://github.com/jundot/omlx) 0.8.9, in `/Applications`.
2. Splash M1 1.9.2, a community port for M1 and M2 (139 MB). It is not signed by
   an identified developer, and its author tested the release only on a 64 GB
   M1 Max:

```bash
mkdir -p ~/opt/splash-m1-1.9.2 && cd ~/opt/splash-m1-1.9.2
curl -L -o splash.tar.gz https://github.com/paperniuk/splash/releases/download/1.9.2-m1/splash-1.9.2-m1-arm64-macos26.tar.gz
shasum -a 256 splash.tar.gz   # 401fc65fe77ebbd6a0c5cc69880ac3e780db6b1c3400fe9a044b7884f4998ee6
tar xzf splash.tar.gz
```

3. Weights (22.3 GB, two files) and the draft model (0.8 GB), from the root of
   this checkout:

```bash
mkdir -p models/Qwen4-35B-A3B-UD-IQ1_M models/Qwen4-35B-A3B-DFlash2
for i in 1 2; do
  curl -L --retry 5 -C - --output-dir models/Qwen4-35B-A3B-UD-IQ1_M -O "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-0000$i-of-00002.gguf"
done
for f in config.json model.safetensors; do
  curl -L --retry 5 -C - --output-dir models/Qwen4-35B-A3B-DFlash2 -O "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/main/$f"
done
```

4. With oMLX stopped, merge the settings into its config, `~/.omlx`. This backs up
   the two files it changes and keeps the API key:

```bash
python3 scripts/omlx_setup.py
```

## Serve

```bash
./serve.sh
```

OpenAI-compatible at `http://127.0.0.1:8090/v1`. Clients need the model id
`Qwen4-35B-A3B` exactly and the oMLX API key; unlike llama.cpp, oMLX rejects other
model ids. The log is `logs/omlx.8090.log`, and Splash's own logs are in
`~/.omlx/logs/splash/`. The model unloads after 10 idle minutes and takes about 5
seconds to load again.

Start oMLX this way, not from its app, which does not run the memory guard. To
change a setting, rerun `scripts/omlx_setup.py`; `--help` lists them.

## Caveats

* **From about 100k it often misses a change of subject near the end of a long
  message.** After 47k tokens of a novel and then 16k of documentation in one
  message, 9 of 20 answers named the documentation as the latest text at 100k
  (llama.cpp: 6 of 20). Not tested at 127k on Splash; llama.cpp got 5 of 20
  there. Put new material in its own message.
* **Two slots help less than the name suggests.** A short request sent while a
  long reply was being written waited 9.6 s, until that reply was nearly done. The
  long conversation stayed cached, which one slot was not tested for.
* **Two conversations near 128k at once were not tested.** Two of 58k were: no
  guard stop, 14 % free memory, but the new one took 122 s to start.
* **Memory use varies between runs.** With one slot at 9 GB the same session once
  fell to 8 % free memory with 447 MiB of swap growth.
* **It reads a lot from the SSD,** because about half the experts do not fit in
  memory: 294 GB over the 28-turn session. These are reads, not writes. Cached
  prompts are written to the SSD too, up to 16 GB kept across restarts.
* **256k was not tested** on Splash.
* **Not measured with Low Power Mode on.** Expect lower speeds.
* **IQ1_M is a very small quant.** Unsloth reports 93.4 % accuracy against 95.3 %
  at full precision, and tool calling 3 points below UD-Q8_K_XL. Neither was
  measured here; the tool-call checks in `scripts/toolcall_smoke.py` pass.

# Inkling 2 Mini, 64k/slot (an earlier default)

The branch default until 2026-12-25, now started with `./serve_inkling.sh`. In
the rest of this file, "default" means that script's default.

**Tumwater requirement: every slot must have at least 64k context.** Configs
below that are not candidates, regardless of throughput.

The fastest measured total throughput under the **tumwater replay** that
satisfies 64k/slot is **llama.cpp with two 64k slots, q8_0 KV, ubatch 64**:
**4.00 output t/s aggregate, 7.54 t/s per stream, 2.21 turns/min**, at a
36k-token median prompt (TTFT p50 46.4 s, peak wired+compressed 14.2 GiB).
This is the default of `serve_inkling.sh`.

A three-slot 64k q4_0 config has more lanes but loses at depth: **3.44 output
t/s, 1.96 t/s per stream, 2.12 turns/min**, peak 15.1 GiB. The third cache
leaves no memory headroom. Four 64k slots and three q8 slots both OOM.

Two paths remain available, but only one is a 64k tumwater config:

* **llama.cpp (Metal)**, pinned source build, UD-IQ2_XXS weights (7.89 GiB).
  Default: **2 × 64k, q8_0 KV, ub64**, OpenAI-compatible. One slot is the
  fastest single stream; three q4 slots are an experiment.
* **erisinky**, Rust + Metal from `znation/erisinky@m1-latest`. Its single
  stream at 64k is faster than llama.cpp (**16.9 vs 14.1 t/s**), but its
  parallel server is four lanes at **16k each**, so **erisinky quad is not a
  tumwater config** and is not the default. It remains experimental via
  `scripts/serve_quad.sh` with `ALLOW_SUB64K=1`.

The previous branch tuned Qwen3.8-Flash-Next / Qwen3.8-27B for an M5 Max with
128 GB. None of that carries over: Flash-Next is 83.6 GB, the 27B builds are
9-16 GB before KV, and this machine's Metal working set is 12.7 GB. Inkling 2
Mini is a 26.4B/5.4B-active looped MoE; at IQ2_XXS it is **7.89 GiB**.

## Result

### Tumwater replay (36k median prompt, 12 warm + 4 scored turns, cap 128)

| arm | sessions | agg out t/s | stream t/s p50 | TTFT p50 | turns/min | peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| **2 × 64k, q8 KV (default)** | 2 | **4.00** | **7.54** | 46.4 s | **2.21** | 14.2 |
| 3 × 64k, q4 KV | 3 | 3.44 | 1.96 | 35.9 s | 2.12 | 15.1 |

Both arms used the same 4-session tumwater fixture; the session count is the
server's resident-slot count. The 2-slot arm wins total output, per-stream
decode, turns/min, and memory. The replay was shortened (4 scored turns,
`max_out=128`) because the full 16-turn arm takes hours at 36k depth.

### Warm 4k shallow reference

| shape | decode per stream | aggregate | cold 4k TTFT |
|---|---:|---:|---:|
| 2 × 64k, q8 KV, ub64 (`NP=2`, default) | 9.6 t/s | 19.4 t/s | 165 s |
| 3 × 64k, q4 KV, ub128 (`NP=3`) | 7.5–7.8 t/s | 22.7–23.3 t/s | ~48 s |
| 2 × 64k, q4 KV, ub128 | 9.3 t/s | 18.7 t/s | 136 s |
| 1 × 64k, q8 KV, ub128 (`NP=1`) | **14.1 t/s** | 14.1 t/s | 67 s |

The 3-slot arm is faster only at shallow depth. It is not the default.
Rejected by the 64k fit test: 3 × 64k q8, 4 × 64k q4, and 2 × 64k q8 at ub128
(all Metal OOM). Erisinky quad is fast (29–32 t/s) but is 4 × 16k, so it fails
the requirement.

Single-stream microbenchmark at shallow depth, same model: **15.9 t/s** at
depth 0, 14.8 at 4k, 13.1 at 8k; prefill 126 t/s at 512 tokens, 94 t/s at 8k.
The M1 IQ2_XXS matvec sweep added 4.6% to decode (14.66 → 15.34 t/s).

## Hardware

| | |
|---|---|
| CPU | Apple M1 Pro, 8 performance + 2 efficiency cores |
| GPU | integrated, 16 cores, `MTLGPUFamilyApple7`, simdgroup matrix, no tensor API |
| RAM | 16 GB unified (`recommendedMaxWorkingSetSize` = 12.7 GB) |
| OS | macOS 27 |

The M1 Pro has no tensor API (llama.cpp logs `has tensor = false`), so the
M5-only MMA paths are off. The stock pre-M5 kernels are what run.

## Install

### 1. Build llama.cpp

The Homebrew bottle is v1.0.0 (b12359) and **does not know `inkling2_loop`**.
This branch pins a later commit and builds it without Xcode's Metal toolchain
(see the script header):

```bash
scripts/build_llama.sh          # ~1 minute after clone, into ~/opt/llama-cpp
```

The `.metal` sources are installed beside the binaries and compiled by
Metal.framework at startup (~5 s, once per process). The only source change is
disabling the build-time metallib target.

### 2. Weights

```bash
mkdir -p ~/opt/inkling && cd ~/opt/inkling
curl -L --retry 5 -O \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf
# optional higher-quality quant for QUALITY=1 (9.14 GB):
curl -L --retry 5 -O \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q2_K_XL.gguf
# optional: erisinky's experimental 16k-lane path uses the 8.2 GB mixed
# Q2_K/Q2_0 build; make it once (needs the llama.cpp quantizer from step 1):
curl -L --retry 5 -O \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-Q4_K_M.gguf
scripts/quantize_inkling_m1.sh
```

### 3. Serve

```bash
./serve_inkling.sh                       # 2 slots x 64k, q8 KV, :8090 (default)
NP=3 KV=q4_0 UB=128 ./serve_inkling.sh   # 3 slots x 64k, faster shallow only
NP=1 KV=q8_0 UB=64 ./serve_inkling.sh    # 1 slot x 64k, fastest single stream
CTX=32768 ./serve_inkling.sh             # refused: under the 64k tumwater minimum
```

OpenAI-compatible at `http://127.0.0.1:8090/v1`, model id `Inkling-2-Mini`.
Logs go to `logs/llama.8090.log`.

Env: `MODEL NP CTX MIN_CTX UB KV NCMOE QUALITY CACHE_RAM CTXCP PORT HOST ALIAS
LOG_DIR THREADS LLAMA_DIR LLAMA_BIN`. `CTX` is per slot and must be at least
`MIN_CTX` (default 65,536); the server's total context is `NP * CTX`.
`ALLOW_SUB64K=1` bypasses the guard only for non-tumwater experiments.

### 4. Experimental: erisinky four-lane server (not tumwater-eligible)

```bash
scripts/build_erisinky_latest_m1.sh     # znation/erisinky@m1-latest, into ~/opt/erisinky-latest
ALLOW_SUB64K=1 scripts/serve_quad.sh    # OpenAI :8090, four 16k lanes
```

This path is faster in aggregate (29-32 t/s) but only has **16k per lane**.
It is excluded from all tumwater comparisons and is not wired into
`serve_inkling.sh`.

`POST /v1/chat/completions` (streamed or not), `GET /v1/models`, and
`/health`. Up to four requests decode together. A request that arrives while
others are decoding is prefilled into a free lane; prefill pauses the active
batch, then all busy lanes resume together. Tool calls, `reasoning_content`,
and streamed usage work.

Prompt cache: each lane snapshots its conv state on the GPU at the end of a
prompt, inside the same command buffer as the prefill. A later prompt whose
complete cached prompt is its prefix restores that state and prefills only the
new suffix; lane affinity picks the matching free lane. Measured 5.6k depth:
**28.0 s fresh prefill → 0.8 s cached**, identical output. Four lanes' second
turn: **2.6 s, all four `cached_tokens: 19`**.

`scripts/run_quad.sh p1.txt p2.txt p3.txt p4.txt 16` is the CLI batch
equivalent. It writes `out1..out4.txt`; all four are byte-identical to the
single-stream output when the prompts match.

## Why llama.cpp and these flags

| lever | setting | evidence |
|---|---|---|
| engine | **llama.cpp** pinned `4af4bb6`, M1 matvec constants | only tested engine with an OpenAI server that fits **three** 64k slots. Strata SQ-10 clamps to 12k; erisinky's single 64k stream is faster (16.9 t/s) but its parallel server is 16k/lane, and 2×64k needs KV8 with no server; LAMQ OOMs at 8k |
| weights | **UD-IQ2_XXS, 7.89 GiB** | Q2_K_XL (8.50 GiB) measures the same decode at 4×16k (15.55 vs 15.87 t/s) and has better Unsloth KLD (0.0595 vs 0.0726) / top-1 (91.6% vs 90.6%). At 2×64k it starts with q8 KV but OOMs during two concurrent 4k prefills; with q4 KV + ub128 it runs at 18.4 t/s aggregate (5% below IQ2) and prefills 12% faster. IQ1_S saves only 0.25 GiB |
| slots × context | **2 × 65536** | tumwater default: 4.00 output t/s, 7.54 per stream, 2.21 turns/min, peak 14.2 GiB. Three q4 slots are faster shallow but 3.44/1.96 at depth. Four 64k slots OOM; three q8 slots OOM |
| ubatch | **64** (default) | required for two 64k q8 slots. The 3-slot q4 experiment uses ub128 |
| KV type | **q8_0** | full-precision KV, two slots. q4_0 allows a third slot but replay throughput collapses at 36k depth |
| flash attention | **on** | required for the quantized KV cache |
| prompt cache | `-cram 0 --no-cache-idle-slots` | on 16 GB the 8 GiB default competes with the weights. Idle slots keep their KV in place instead of snapshotting to RAM and dropping it |
| checkpoints | `-ctxcp 1` | the default 32 multiplies SWA state per slot |
| CPU MoE | **off** | `-ncmoe 4` measured 14.25 vs 14.22 t/s at 1×64k, and costs ~40% aggregate at 2×64k (11.2 vs 19.4) |
| f16 KV / FA off | not used | f16 at 8k measured 14.45 vs 13.08 t/s but does not fit the required shape; q8 needs FA |

**Not carried over from the M5 branch:** Splash (no Inkling support, closed
source), mlx-serve (no `inkling2_loop` support; its MLX 4-bit build is 17.3
GB), Kapitsa, and the 27B/Flash-Next defaults. They cannot run this model on
this machine.

**Speculative decoding is unavailable.** llama.cpp has a DSpark path, but the
shipped `Inkling-2-Mini` drafter GGUFs do not load: the newer one has a
5120-row `joint_proj` where the loader expects 2816 and is a head-only delta
(38 tensors vs 58 expected); the `_Old` one has a padded-vocabulary mismatch.
N-gram speculation was measured on a copy-heavy prompt: 14.3-14.8 t/s against
14.9 baseline, so it is off. No Metal MTP drafter exists for the looped
architecture yet.

## Engine experiments

Three other engines were measured on this machine; none displaces the default
because of context or correctness.

| engine | best per-stream | context | result |
|---|---:|---|---|
| **llama.cpp IQ2_XXS (default)** | **4.00 t/s aggregate replay** (7.54 per stream) | 64k | correct, ships |
| Strata 0.1.67, native SQ-10, DSpark | **19.9 t/s** | **12,288 max** | engine auto-clamps 64k to 12,288 with q4 KV and one slot (3,776 with int8/two slots); SQ-10 weights are 9.75 GiB and 64k KV is 2.8 GiB, over the 11.84 GiB working set. Its GGUF path allocates a 15 GiB arena for IQ2 and OOMs |
| erisinky (Rust + Metal, m1-latest) | **17.1 t/s at 64k** | 64k | correct after the 2026-11-29 decode-step fix, attention split fix, snapshot restore (0.51 s), optional pass-3 mask, and duo union MoE; 27.5 t/s short, 23.6 at 5.6k. Duo: 29.4 aggregate at 2×32k; 2×64k fp16 OOMs, and the KV8 variant fits capacity but has no 64k server. m1-latest's legacy multistream/offload lib is feature-gated off. |
| LAMQ 8.9 GB + DSpark | 16.1 t/s short, 2.4 at 4k | OOM at 8k | one request at a time, no long prompt |

Strata is the fastest correct engine on this Mac but cannot hold the required
context. erisinky is now correct and faster single-stream at 64k (16.9 t/s).
**15 t/s at 64k is now cleared** (16.9 t/s; 18.85 with the pass-3 mask).
The next ceiling is attention+MoE; 20+ t/s needs batching, speculation, or the
quality tradeoff. `duo` reaches 29.4 aggregate at 2×32k with union-expert MoE; 2×64k does not fit.

## Clients

The server announces `Inkling-2-Mini`. llama.cpp accepts any requested model
id, so the existing pi/omp configs keep working without an edit even though
they still send `Qwen3.8-27B-MLX-Serve-4bit` (verified: HTTP 200 for the old
ids and for `Inkling-2-Mini`).

Checked against this server (`scripts/toolcall_smoke.py`):

| field | value |
|---|---|
| tool calls | streamed `delta.tool_calls`; parallel calls work; `finish_reason: tool_calls` |
| reasoning | separate `reasoning_content`, never inline `think` |
| context | 64k per slot, 2 slots by default |
| input | text. Inkling is multimodal, but the 0.64 GB mmproj is not loaded by default on a 16 GB machine |

## Measured

All runs 2026-11-24 on the machine above, serialized, with the other engine
stopped. Prompts are the llama.cpp README slices in `data/`; the real tumwater
fixture is not on this machine. Full table and caveats in
[`RESULTS.md`](RESULTS.md).

| shape | result |
|---|---|
| decode, 1 stream, 0 / 4k / 8k depth | 15.87 / 14.80 / 13.08 t/s |
| decode, 1 × 64k stream, wire, 4k depth | **14.1 t/s** (15.3 engine timing) |
| decode, 3 × 64k streams, warm 4k (experiment) | 22.7–23.3 t/s aggregate, 7.5–7.8 per stream |
| decode, 2 × 64k streams, warm prefix | 19.4 t/s aggregate, 9.6 per stream |
| prefill, pp512 / pp2048 / pp8192 (ub512) | 125.6 / 106.5 / 94.0 t/s |
| TTFT, replay 36k median, 2×64k default | 46.4 s p50 / 54.7 s p90 |
| TTFT, 4k cold / cached, 1×64k | 67 s / 0.34 s |
| TTFT, 4k cold / cached, 2×64k | 165 s / 1.03 s |
| 62,970-token prompt, 2×64k q8 ub64 | **1570.6 s cold / 2.02 s cached**, no OOM |
| memory | 7.89 GiB weights + ~1 GiB compute + 1 × ~1.1 GiB q8 KV at 64k; the 3-slot q4 experiment uses ~1.6 GiB of KV |

## Harnesses

All stdlib-only and engine-agnostic:

```bash
python3 scripts/openai_stream_bench.py --base-url http://127.0.0.1:8090/v1 \
    --model Inkling-2-Mini --prompt-file data/long_prompt.txt --reps 2 \
    --concurrency 2 --max-tokens 96

python3 scripts/toolcall_smoke.py --base-url http://127.0.0.1:8090/v1 \
    --model Inkling-2-Mini
```

llama.cpp's microbenchmark:

```bash
GGML_METAL_PATH_RESOURCES=$HOME/opt/llama-cpp/build/bin \
  $HOME/opt/llama-cpp/build/bin/llama-bench \
  -m ~/opt/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  -p 512 -n 64 -d 0,8192 -ngl 999 -fa on -ctk q8_0 -ctv q8_0
```

## Caveats

* **The real tumwater workload was not replayed.** There is no fixture on this
  machine. The prompts are llama.cpp README slices; the turn-loop harness has
  the same mechanics but synthetic content.
* **64k prefill is slow.** At 2×64k the server prefills 77.9 t/s at 2k tokens
  but 42.2 t/s at 57k, so a full 62,970-token cold prompt took **1570.6 s
  (26 min)**. The same prompt again took 2.02 s from the prefix cache. This is
  the dominant cost for long sessions; three q4 slots add concurrency, not
  prefill throughput.
* **The default is 2 × 64k, q8 KV.** Three q4 slots are faster at shallow
  depth but lose at 36k replay depth and use almost all 16 GB. Four 64k slots
  and three q8 slots OOM. Erisinky has a faster single 64k stream and a faster
  four-lane path, but not four lanes at 64k.
* **No quality evaluation was run.** The quant comparison uses Unsloth's
  published KLD/top-1 table, not task scores on this machine.
* **The host was not quiet.** Other user apps were running; runs were
  serialized one engine at a time. Numbers that matter were repeated and
  agreed within ~5%.
