# Qwen3.8-27B at 128k on a 16 GB M1 Pro

> **Not this branch's default server.** That is Inkling 2 Mini, in the
> [repo root](../README.md). This folder is the earlier (October 2026)
> Qwen3.8-27B setup for the same Mac. It is self-contained: run every command
> below from inside `qwen3.8-27b/`. The two servers should not run at once —
> each needs most of the 16 GB.

A local LLM inference stack optimized specifically to run the following combination as fast as possible:

* A Qwen-3.8-27B model
* A 2021 16-inch MacBook Pro with an Apple M1 Pro (8 performance + 2 efficiency cores, 16-core GPU) and **16 GB of unified memory**, on macOS 27 with **Low Power Mode on**

Requirements, in priority order:

1. **The Mac must stay responsive.** CPU, GPU and desktop share the same 16 GB, so the model may never squeeze the desktop into a freeze.
2. **A 128k-token context window.**
3. As fast as possible within those two. Spilling to disk is acceptable in principle — in practice it is what froze the Mac (see below).

The original target — a 2019 Linux iMac with a Vega 48 and a GTX 1070 eGPU — is in git history: [`RESULTS.md` at `416faf6`](https://github.com/znation/qwenrunner/blob/416faf6/RESULTS.md).

## Result

Every number below was measured on this machine with Low Power Mode on and is reproduced in [`RESULTS.md`](RESULTS.md), which also records the configurations that failed and why.

| lever | setting | evidence |
|---|---|---|
| runtime | llama.cpp @ `aa5e0092`, Metal + Accelerate | Metal has every op this hybrid model needs, `GATED_DELTA_NET` included |
| model | **`models/Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf`** (ISTA-DASLab, 9.61 GB, 2.75 bpw) | the largest quant that leaves the desktop room at 128k; UD-IQ3_XXS needs ~12 GiB of Metal at 128k, UD-Q4_K_M and UD-Q3_K_XL thrash the SSD. **Quality cost:** perplexity +74.5 % vs the iMac's UD-Q4_K_M on the Gutenberg corpus, but +3.5 % on the README corpus — see `RESULTS.md` |
| KV cache placement | **`-nkvo`** — in CPU memory, not Metal | a Metal KV cache is wired in full at load (2.25 GiB at 128k) and pushed free memory to 1 %; in CPU memory the untouched part is compressed away (2.1 of 2.5 GiB) |
| output head | **`-ot '^output=CPU'`** | the output tensors sit at file offset 0, so on Metal they force the whole file into the wired mapping; required for anything but full offload |
| KV dtype | `q4_0/q4_0` + `-fa on` | 128k at q4_0 is 2.25 GiB; f16 would be 8 GiB |
| micro-batch | `-ub 256` | indistinguishable from 512 (59.2 vs 59.6–60.1 t/s prompt, 3.13 vs 3.12 t/s gen); slightly less Metal |
| slots | **`-np 2 -kvu`** | both slots share the 128k pool and each may use all of it; an agent's side request no longer evicts the main conversation. Same speed (3.10 t/s) |
| server caches | `--cache-ram 0 --ctx-checkpoints 4` | the defaults allow 8 GiB of saved prompt states and 32 × 150 MiB checkpoints per slot |
| threads | **`-t 4`** | 2–4 equivalent (3.12–3.18 t/s), 8 is 18 % slower — the CPU side is many tiny ops, each a barrier |
| MTP | **off** in this layout | 88 % of drafts accepted, yet generation fell 3.15 → 2.29 t/s |

**With the full 128k context allocated:**

| conversation depth | prompt t/s | generation t/s | desktop stall probe (max) |
|---|---|---|---|
| ~500 tokens | ~59 | **3.15** | 18 ms |
| 32 691 tokens | 51.7 | **2.02** | 25 ms |
| 130 729 tokens (full) | 33.5 average (65 min prefill) | **0.235** | 103 ms |

The full-depth run went through `./serve.sh` itself and never tripped the guard. Against the iMac at the same full 128k depth, prefill is faster (33.5 vs 29.8 t/s) but generation is 5× slower (0.235 vs 1.19 t/s): attention over the whole cache runs on the CPU here, where the iMac kept its cache on two GPUs.

The binding constraint is memory, not compute. With the context capped at 8k so the KV cache can live on Metal, the same model generates **6.62 t/s** — keeping the 128k cache in CPU memory costs half the generation speed, because the recurrent state moves with it and the token graph then splits between Metal and the CPU at every layer (323 splits vs 3).

## Prerequisites

Three things are deliberately not committed (see `.gitignore`): the model weights, the vendored llama.cpp checkout (which carries its own `.git`), and the build.

```
# 1. Xcode Command Line Tools (clang, Metal compiler) and cmake
xcode-select --install
brew install cmake

# 2. pinned llama.cpp
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout aa5e0092fdb8980b9e89498dfb73049b4fe204c2

# 3. the model (9.61 GB)
mkdir -p models
curl -fL -o models/Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf \
  https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/resolve/main/Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf
./scripts/dl_smaller.sh        # optional: the unsloth quants compared in RESULTS.md
```

`models/` and `third_party/` can be symlinks, for example `ln -s ../models models` if the weights are already in the repo root's `models/`.

## Build

```
./scripts/build.sh
```

Metal + Accelerate BLAS + the CPU backend (`-mcpu=native+dotprod`), with the Metal shaders embedded in the binary. `third_party/llama.cpp` is never patched.

## Run

```
./serve.sh                       # 128k context → http://127.0.0.1:8080
PORT=8081 ./serve.sh             # any setting is overridable via env
```

`serve.sh` prints the configuration and the live memory baseline, then runs `llama-server` under `scripts/guard.py`, which kills it if the desktop starts to suffer:

* **desktop stalls** — the primary limit. Once a second the guard times an exec of `/usr/bin/true` and a touch of memory it otherwise leaves idle; two probes over 1 s (or one over 3 s) kill the server. Idle baseline: 4–14 ms.
* backstops: system wired memory over 13 GiB, memory-free % under 5 for 5 s, critical memory pressure for 2 s, swap growth over 3 GiB. (The experiment harness uses 1 GiB; serve.sh allows 3 because filling the 128k cache legitimately pages idle desktop memory out — +1.9 GiB at the full 130k, with stall probes never above 103 ms.)

It forwards `SIGINT`/`SIGTERM` to the server, so Ctrl-C actually stops it — otherwise an orphaned server would keep ~9 GiB wired.

**Read the printed baseline.** The desktop is the other tenant of this memory, and its own wired memory drifted from 1.7 to 4.5 GiB within an hour (Apple Intelligence's on-device model loads and unloads on its own). A run that fits at one baseline can hit a limit at the other.

**The KV cache fills as a conversation grows.** Allocating 128k is nearly free; *using* it is not — a full 128k context adds the whole 2.25 GiB back. See `RESULTS.md` for the measured cost at depth.

Qwen-3.8-27B is a thinking model: a `max_tokens` smaller than its reasoning trace returns an empty `content` with everything in `reasoning_content`.

## Harness

| script | purpose |
|---|---|
| `scripts/build.sh` | configure + build llama.cpp with Metal, pinned revision |
| `serve.sh` | launch `llama-server` under the memory guard |
| `scripts/guard.py` | memory guard + measurement: desktop-stall probe, wired / free % / pressure / swap limits, Metal memory via `ioreg`, per-process footprint and disk reads via `libproc`, `cpu_busy_pct`, `bg_cpu_pct`, Low Power Mode |
| `scripts/server_ab.py` | A/B arms of real `llama-server` configurations at the full 128k allocation, including MTP |
| `scripts/bench.py` | `llama-bench` sweeps (`threads`, `batch`, `kv`, `ngl`, …) — relative questions only, since it never allocates the 128k cache |
| `scripts/quant_compare.sh` | per-quant perplexity on the iMac's corpus and protocol, plus speed in the serving layout |
| `scripts/wait_idle.py` | block until a workload's CPU — or the whole host's — goes quiet |
| `scripts/gguf_head.py` | read GGUF metadata and the tensor layout from a local file or a URL without downloading it |

Measurement traps this harness exists to catch on this Mac:

* **Thrash freezes the desktop; wired memory alone does not.** Leaving layers to be re-read from the SSD read 78–149 GB per request and froze the Mac, while configurations wiring 12.5–13.2 GiB without thrash kept the stall probe under 33 ms. Judge a configuration by the stall probe, not by how much it wires.
* **`-ngl` alone frees no Metal memory** with these GGUFs — add `-ot '^output=CPU'` (see "Metal mapping" in `RESULTS.md`).
* **`llama-bench` does not allocate serve.sh's context.** Use `scripts/server_ab.py` for anything where the 128k cache decides the fit.
* **The desktop is busy.** Photos analysis, Spotlight indexing each new GGUF and XProtect scans held 9–37 % of the CPU through this work; every record carries `bg_cpu_pct`, and comparisons repeat their winner.
* **`llama-server -lv 3` hides buffer sizes** — use `-lv 4` to see where memory goes.
