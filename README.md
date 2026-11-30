# qwenrunner — Inkling 2 Mini, 64k/slot on a 16 GB M1 Pro

A local inference stack for **Inkling 2 Mini** on **this Mac: M1 Pro, 16 GB
unified memory, 16-core GPU**.

Two paths ship:

* **llama.cpp (Metal)** from a pinned source build with **UD-IQ2_XXS** weights,
  **one slot at 64k context** (or two), q8_0 KV. This is the OpenAI-compatible
  server and the default `serve.sh`.
* **erisinky**, the Rust + Metal engine from `znation/erisinky@m1-latest`,
  built for this SoC. Its `quad` command decodes **four streams together**
  with shared dense weights and a union-expert MoE inside each pair. It is the
  fastest measured aggregate on this machine. It now has an OpenAI-compatible
  server (`scripts/serve_quad.sh`).

The previous branch tuned Qwen3.8-Flash-Next / Qwen3.8-27B for an M5 Max with
128 GB. None of that carries over: Flash-Next is 83.6 GB, the 27B builds are
9-16 GB before KV, and this machine's Metal working set is 12.7 GB. Inkling 2
Mini is a 26.4B/5.4B-active looped MoE; at IQ2_XXS it is **7.89 GiB**, which
leaves room for a 64k slot; the second slot trades per-stream speed for
aggregate throughput.

## Result

Measured on this machine, one engine at a time, with the harnesses in
`scripts/` (method and all runs in [`RESULTS.md`](RESULTS.md), "M1 Pro 16 GB"):

| shape | decode per stream | aggregate | cold 4k TTFT | cached TTFT |
|---|---:|---:|---:|---:|
| **1 × 64k, q8 KV, ub128 (default)** | **14.1 t/s** | 14.1 t/s | 67 s | **0.34 s** |
| 2 × 64k, q8 KV, ub64 (`NP=2`) | 9.6 t/s | **19.4 t/s** | 165 s (2 at once) | 1.03 s |
| 2 × 64k, q4 KV, ub128 (`NP=2 KV=q4_0`) | 9.3 t/s | 18.7 t/s | **136 s** (2 at once) | 0.54 s |
| 2 × 64k, q8 KV, ub128, 4 CPU expert layers | 5.5 t/s | 11.2 t/s | 355 s (2 at once) | 1.04 s |
| 2 × 64k, Q2_K_XL weights, q4 KV, ub128 (`QUALITY=1 KV=q4_0`) | 9.1 t/s | 18.4 t/s | 146 s (2 at once) | 0.60 s |
| 4 × 16k, q8 KV, ub512 (`FLEET=1`) | 6.3 t/s | **25.4 t/s** | 153-243 s (4 at once) | 1.25 s |
| **4 × 16k ctx, erisinky quad, 4 × 5.6k prompts** (OpenAI server) | **7.96 t/s** | **31.8 t/s** | 118 s (4 at once) | n/a |

The default is the fastest **single stream at 64k**: **14.1 t/s end to end**
against the harness. The engine's own timing for the same 4k depth is
**15.3 t/s**; the rest is HTTP/detokenization. Two slots raise aggregate to
19.4 t/s but each stream drops to 9.6. `FLEET=1` reaches 25.4 t/s aggregate
at 16k per slot.

**erisinky quad is 25% ahead of the llama.cpp fleet shape**: 31.8 t/s
aggregate at four 5.6k prompts in 16k contexts, 2.7 GiB of K/V for all four,
118 s to prefill all four at `INK_CHUNK=512` (1024 OOMs). All four streams
are byte-identical to the single-stream output on the same prompt. The 16k is
the context capacity, not tested depth: four full 16k prompts need ~7.7 GiB
of K/V and do not fit beside the 8.2 GiB of weights. The OpenAI server path
is `scripts/serve_quad.sh` (or `ENGINE=erisinky ./serve.sh`).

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
# erisinky quad uses the 8.2 GB mixed Q2_K/Q2_0 build; make it once (needs the
# llama.cpp quantizer from step 1):
curl -L --retry 5 -O \
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-Q4_K_M.gguf
scripts/quantize_inkling_m1.sh
```

### 3. Serve

```bash
./serve.sh                       # 2 slots x 64k, q8 KV, :8090
KV=q4_0 ./serve.sh               # 2 x 64k, faster cold prefill
NP=1 ./serve.sh                  # 1 x 64k
FLEET=1 ./serve.sh               # 4 x 16k, max aggregate
```

OpenAI-compatible at `http://127.0.0.1:8090/v1`, model id `Inkling-2-Mini`.
Logs go to `logs/llama.8090.log`.

Env: `MODEL NP CTX UB KV NCMOE FLEET QUALITY CACHE_RAM CTXCP PORT HOST ALIAS
LOG_DIR THREADS LLAMA_DIR LLAMA_BIN`. `CTX` is per slot; the server's total
context is `NP * CTX`.

### 4. Fastest measured path: erisinky four-lane server

```bash
scripts/build_erisinky_latest_m1.sh     # znation/erisinky@m1-latest, into ~/opt/erisinky-latest
scripts/serve_quad.sh                   # OpenAI :8090, four 16k lanes
# or the single entry point:
ENGINE=erisinky ./serve.sh
```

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
| engine | **llama.cpp** pinned `4af4bb6`, M1 matvec constants | only tested engine that loads Inkling 2 Mini and holds a 64k prompt with a correct output. Strata SQ-10 is faster (19.9 t/s) but clamps to 12k context; erisinky's corrected decode path is 17.1 t/s at 64k on m1-latest, above llama.cpp single-stream, and its duo path does 29.4 t/s aggregate at 2×32k (union-expert MoE default); 2×64k does not fit; LAMQ OOMs at 8k. See "Engine experiments" below |
| weights | **UD-IQ2_XXS, 7.89 GiB** | Q2_K_XL (8.50 GiB) measures the same decode at 4×16k (15.55 vs 15.87 t/s) and has better Unsloth KLD (0.0595 vs 0.0726) / top-1 (91.6% vs 90.6%). At 2×64k it starts with q8 KV but OOMs during two concurrent 4k prefills; with q4 KV + ub128 it runs at 18.4 t/s aggregate (5% below IQ2) and prefills 12% faster. IQ1_S saves only 0.25 GiB |
| slots × context | **1 × 65536** | per-stream default: 14.1 t/s. Two slots at 64k need ub64 and decode 9.6 t/s each (19.4 aggregate); 1×64k with ub128 is the fastest correct single stream. 4×64k does not fit |
| ubatch | **128** (1 slot) | 1×64k q8 fits ub128. Two slots at 64k need ub64 for the graph compute buffer; q4 KV halves the cache and allows ub128 there |
| KV type | **q8_0** | full KV precision at 64k and 14.1 t/s. q4 is only for 2×64k cold-prefill (18.7 aggregate, 0.54 s cached) and for Q2_K_XL at that shape |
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
| **llama.cpp IQ2_XXS (default)** | **14.1 t/s** | 64k | correct, ships |
| Strata 0.1.67, native SQ-10, DSpark | **19.9 t/s** | **12,288 max** | engine auto-clamps 64k to 12,288 with q4 KV and one slot (3,776 with int8/two slots); SQ-10 weights are 9.75 GiB and 64k KV is 2.8 GiB, over the 11.84 GiB working set. Its GGUF path allocates a 15 GiB arena for IQ2 and OOMs |
| erisinky (Rust + Metal, m1-latest) | **17.1 t/s at 64k** | 64k | correct after the 2026-11-29 decode-step fix, attention split fix, snapshot restore (0.51 s), optional pass-3 mask, and duo union MoE; 27.5 t/s short, 23.6 at 5.6k. Duo: 29.4 aggregate at 2×32k; 2×64k OOMs. m1-latest's legacy multistream/offload lib is feature-gated off. |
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
| context | 64k per conversation at the default shape |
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
| decode, 2 × 64k streams, warm prefix | 19.4 t/s aggregate, 9.6 per stream |
| decode, 4 × 16k streams, warm prefix | 25.4 t/s aggregate, 6.3 per stream |
| prefill, pp512 / pp2048 / pp8192 (ub512) | 125.6 / 106.5 / 94.0 t/s |
| TTFT, 4k cold / cached, 1×64k default | 67 s / 0.34 s |
| TTFT, 4k cold / cached, 2×64k | 165 s / 1.03 s |
| 62,970-token prompt, 2×64k q8 ub64 | **1570.6 s cold / 2.02 s cached**, no OOM |
| memory | 7.89 GiB weights + ~1 GiB compute + 1 × ~1.1 GiB q8 KV at 64k (2.2 GiB for two slots) |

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
* **64k prefill is slow.** At the default shape the server prefills 77.9 t/s
  at 2k tokens but 42.2 t/s at 57k, so a full 62,970-token cold prompt took
  **1570.6 s (26 min)**. The same prompt again took 2.02 s from the prefix
  cache. This is the dominant cost for long sessions.
* **One correct 64k stream: llama.cpp 14.1 t/s wire; erisinky 16.2 t/s.**
  Ersinky now clears 15 single-stream, but has no batching/server path, so
  llama.cpp remains the fleet default. 2 × 64k is the practical ceiling
  (4 × 64k was not attempted; 4 × 32k OOMs at ub256).
* **No quality evaluation was run.** The quant comparison uses Unsloth's
  published KLD/top-1 table, not task scores on this machine.
* **The host was not quiet.** Other user apps were running; runs were
  serialized one engine at a time. Numbers that matter were repeated and
  agreed within ~5%.
