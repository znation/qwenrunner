# qwenrunner — Inkling 2 Mini, 64k/slot on a 16 GB M1 Pro

A local inference stack for **Inkling 2 Mini** on **this Mac: M1 Pro, 16 GB
unified memory, 16-core GPU**. It runs **llama.cpp (Metal)** from a pinned
source build with **UD-IQ2_XXS** weights, **two slots at 64k context**, q8_0 KV.

The previous branch tuned Qwen3.8-Flash-Next / Qwen3.8-27B for an M5 Max with
128 GB. None of that carries over: Flash-Next is 83.6 GB, the 27B builds are
9-16 GB before KV, and this machine's Metal working set is 12.7 GB. Inkling 2
Mini is a 26.4B/5.4B-active looped MoE; at IQ2_XXS it is **7.89 GiB**, which
leaves room for 2 × 64k of KV.

## Result

Measured on this machine, one engine at a time, with the harnesses in
`scripts/` (method and all runs in [`RESULTS.md`](RESULTS.md), "M1 Pro 16 GB"):

| shape | decode per stream | aggregate | cold 4k TTFT | cached TTFT |
|---|---:|---:|---:|---:|
| **2 × 64k, q8 KV, ub64 (default)** | **9.6 t/s** | **19.4 t/s** | 165 s (2 at once) | 1.03 s |
| 2 × 64k, q4 KV, ub128 (`KV=q4_0`) | 9.3 t/s | 18.7 t/s | **136 s** (2 at once) | **0.54 s** |
| 2 × 64k, q8 KV, ub128, 4 CPU expert layers | 5.5 t/s | 11.2 t/s | 355 s (2 at once) | 1.04 s |
| 2 × 64k, Q2_K_XL weights, q4 KV, ub128 (`QUALITY=1 KV=q4_0`) | 9.1 t/s | 18.4 t/s | 146 s (2 at once) | 0.60 s |
| 4 × 16k, q8 KV, ub512 (`FLEET=1`) | 6.3 t/s | **25.4 t/s** | 153-243 s (4 at once) | 1.25 s |
| 1 × 64k, q8 KV, ub128 | starts; not fleet-benched | — | — | — |

The default meets the 64k/slot requirement with two live sessions and full
q8 KV precision. It does **9.6 t/s per stream, 19.4 t/s aggregate**. `FLEET=1`
is 31% faster in aggregate but caps context at 16k.

Single-stream microbenchmark at shallow depth, same model: **15.9 t/s** at
depth 0, 14.8 at 4k, 13.1 at 8k; prefill 126 t/s at 512 tokens, 94 t/s at 8k.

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

## Why llama.cpp and these flags

| lever | setting | evidence |
|---|---|---|
| engine | **llama.cpp** pinned `4af4bb6` | only tested engine that loads Inkling 2 Mini and holds a 64k prompt with two slots. LAMQ (MLX) is faster on a 34-token prompt (16.1 vs ~12 t/s), drops to 2.4 t/s at 4k and OOMs at 8k; its server handles one request at a time and returns 503 while busy |
| weights | **UD-IQ2_XXS, 7.89 GiB** | Q2_K_XL (8.50 GiB) measures the same decode at 4×16k (15.55 vs 15.87 t/s) and has better Unsloth KLD (0.0595 vs 0.0726) / top-1 (91.6% vs 90.6%). At 2×64k it starts with q8 KV but OOMs during two concurrent 4k prefills; with q4 KV + ub128 it runs at 18.4 t/s aggregate (5% below IQ2) and prefills 12% faster. IQ1_S saves only 0.25 GiB |
| slots × context | **2 × 65536** | the required shape. 2×64k q8 with ub128 OOMs; ub64 fits. 1×64k fits with ub128; 4×64k does not fit at any ubatch tried |
| ubatch | **64** | 2×64k + q8 KV needs ub64 for the graph compute buffer. q4 KV halves the cache and fits ub128; that prefills 18% faster and decodes 4% slower |
| KV type | **q8_0** | q8+ub64 (19.4 t/s) beats q4+ub128 (18.7 t/s) in aggregate and keeps full KV precision; q4 is the cold-prefill choice and is required for Q2_K_XL at this shape |
| flash attention | **on** | required for the quantized KV cache |
| prompt cache | `-cram 0 --no-cache-idle-slots` | on 16 GB the 8 GiB default competes with the weights. Idle slots keep their KV in place instead of snapshotting to RAM and dropping it |
| checkpoints | `-ctxcp 1` | the default 32 multiplies SWA state per slot |
| CPU MoE | **off** | `-ncmoe 4` is free at 15.9 t/s on one stream but costs ~40% aggregate at 2×64k (11.2 vs 19.4) |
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
| decode, 2 × 64k streams, warm prefix | 19.4 t/s aggregate, 9.6 per stream |
| decode, 4 × 16k streams, warm prefix | 25.4 t/s aggregate, 6.3 per stream |
| prefill, pp512 / pp2048 / pp8192 (ub512) | 125.6 / 106.5 / 94.0 t/s |
| TTFT, 4k cold, 2×64k default | 165 s |
| TTFT, 4k cached, 2×64k default | 1.03 s |
| 62,970-token prompt, 2×64k q8 ub64 | **1570.6 s cold / 2.02 s cached**, no OOM |
| memory | 7.89 GiB weights + ~1 GiB compute + 2 × ~1.1 GiB q8 KV |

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
* **2 × 64k is the configured ceiling.** 1 × 64k fits with q8/ub128. 4 × 64k
  was not attempted because 2 × 64k q8 already needs ub64 and 4 × 32k OOMs
  even at ub256; expect it not to fit.
* **No quality evaluation was run.** The quant comparison uses Unsloth's
  published KLD/top-1 table, not task scores on this machine.
* **The host was not quiet.** Other user apps were running; runs were
  serialized one engine at a time. Numbers that matter were repeated and
  agreed within ~5%.
