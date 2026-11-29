qwenrunner

A local LLM inference stack for agentic coding on a 2019 Intel iMac (8-core /
16-thread Core i9, AMD Vega 10 / Radeon Pro Vega 48 with 8 GB — the display
GPU).

The display GPU is shared with the desktop. The repo's stable cap for it is
**5000 MiB** system VRAM (RESULTS.md "VRAM policy"; desktop drift measured
746–2188 MiB/hour from Firefox video and claude-desktop), with `guard.py`
killing at `CAP` 5500. The disk-spill default holds zero model VRAM, so it
cannot pressure the desktop at all — under gaming the server is simply the
one process that never competes for the card.

The default (`./serve.sh`) runs one **Inkling 2 Mini IQ4_NL** instance
(see "Inkling 2 Mini" below and [`RESULTS.md`](RESULTS.md)): a 26.4B looped
MoE (5.4B active, 128 experts with 8 active per visit, 24 physical layers
visited 48 times per token) from Thinking Machines Lab, released 2026-11-20.
The 14.7 GiB of routed experts stay in RAM as `mmap` pages (`-cmoe`) and the
rest follows the eGPU: with the 1070 attached, `-ngl 99` puts the non-expert
weights (1.26 GiB) on it (`-dev CUDA0`, uncapped, drives no display; the
Vega stays desktop-only) — **unmeasured on the 1070**, verify on first
attach. Without the eGPU those same dense weights go on the Vega
(`-dev Vulkan0 -ngl 99 -cmoe --no-op-offload`), with **two 32k slots**
(`CTX=65536 NP=2` + the DSpark drafter on the Vega — the throughput-max
default, 13.7 t/s aggregate; 64k-per-agent rungs: `CTX=131072 NP=2 NGLD=0`
at ~12.1 aggregate or `CTX=65536 NP=1 NGLD=99` at 12.8 solo; `CTX=65536
NP=1 NGLD=0` at ~2741 MiB is the gaming-proof rung), plus the experts of up to two looped layers
(blk 6-7, 547 MiB each) when the
desktop leaves room: the launch takes the first rung of `LOOP_LADDER`
(layers:ubatch `2:64 2:32 1:64 0:64 0:32`) that fits under `CAP` with the
600 MiB reserve. **With the Vega's DPM forced to `high`** (a root setting that resets at
boot; make it persistent with the bundled unit —
`sudo cp scripts/dpm-high.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now dpm-high.service` —
or set it by hand:
`echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level`)
this measured **8.0 t/s generation and 31.7 prompt** at 2:64 and 8.0 / 28.5
at 2:32, on a quiet machine; at the default `auto` the Vega idles at its
lowest clocks between bursts and the same path gives ~6 t/s (pure CPU
~5.3). The model holds 2.7-3.9 GiB of VRAM. See RESULTS.md "Inkling 2 Mini:
Vega clocks". `--no-op-offload` is what makes it fit: without it the looped graph reserves
a 7–8 GiB compute buffer on the Vega and `guard.py` kills it at load.
`serve.sh` falls back to pure CPU (`-dev none`, zero model VRAM,
gaming-proof) when the desktop already holds too much VRAM at launch, and
`NGL=0 ./serve.sh` forces it. Vision input works
out of the box (`mmproj-Inkling-2-Mini-BF16.gguf`, encoder on the CPU by
default, `MMPROJ_OFFLOAD=1` moves it to the GPU). Reasoning depth is set by
the client via `reasoning_effort` (`none`…`max`, default `high`); sampling
wants temperature 1.0 with no truncation (top-p 1.0, top-k off, min-p 0).

The MoE **expert cache** (`--moe-cache-mib`, llama.cpp's own equivalent of
[Strata](https://github.com/Niko1221/Strata)'s hot-expert VRAM cache) is
wired up as `MOE_CACHE_MIB` but defaults to **0**: measured 3× *slower*
generation on this host (2.13 vs 6.13–6.46 t/s at `-ngl 99` on the Vega),
because the Vega's expert matmuls lose to the 8-thread CPU even with zero
upload cost — the same conclusion as the Swift spill path. It is the right
lever on a GPU whose expert matmuls outpace the CPU.

The previous defaults remain available and are selected automatically by
`MODEL`: `MODEL=models/iq3s/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf ./serve.sh`
runs one **Swift-1.5-Qwen3.8-Flash-Next IQ3_S**
instance served by **disk spill** (see "Disk-spill MoE" below and
[`RESULTS.md`](RESULTS.md)): the 83.74 GB of shards cannot fit in RAM+VRAM, so
`-cmoe` keeps the 512 routed experts on the CPU as `mmap` pages and `-ngl`
follows the eGPU: without it, `-ngl 20` puts 20 layers' attention on the
Vega — measured **4.14 t/s generation, 11.0 t/s prompt** at a peak of
3945 MiB system VRAM including the desktop, which fits the 5500 cap even at
the heavy desktop baseline (2188 MiB); under gaming `guard.py` kills the
server, and `NGL=0` is the gaming-proof rung (3.38 t/s, zero model VRAM).
With the eGPU attached, `-ngl 80` runs the non-expert weights on the 1070
alone (`-dev CUDA0`, uncapped, drives no display; the Vega stays
desktop-only) for ~5.1 t/s — measured on the Vega-only path, unmeasured on
the 1070. Prefill streams the
whole file, so budget ~1 h per 32k tokens of fresh context. Context is
RAM-bound, not VRAM-bound (KV ~14.5 KiB/token): `CTX=65536` (~0.9 GiB) and
`CTX=131072` (~1.9 GiB) are safe — the cost is prefill time, not memory.
No MTP (no Swift draft GGUF) and no mmproj (none fetched) — text-only input.
`CTX=32768`/`NP=1` → one 32k slot. `NGL=80`/`60` buys back ~5.1 t/s
generation at ~5.7 GiB of system VRAM — a light-desktop option only, and
*Vega-only*: with the eGPU attached the spill path passes `-dev CUDA0`, so
those layers land on the 1070 (8 GiB, uncapped, drives no display) and the
Vega stays desktop-only — unmeasured, verify on first attach.

The 27B remains available and is selected automatically by
`MODEL`: `MODEL=models/Qwen3.8-27B-UD-Q4_K_M.gguf ./serve.sh` runs one
**Qwen3.8-27B** instance split across the GPUs and CPU, fitted by llama.cpp's
own `--fit` with a `--fit-target` of `vram_total - fit-cap` on the display
GPU, so the fit budget holds regardless of desktop drift. The device list
depends on whether the Thunderbolt eGPU is attached:

* **eGPU present** — `-dev CUDA0,Vulkan0 -sm layer`: spread across the GTX 1070
  (eGPU), the Vega 10 (built-in display GPU), and the CPU for the rest.
* **eGPU absent** — `-dev Vulkan0 -sm layer`: the Vega 10 plus the CPU. `--fit`
  offloads nothing here (it counts the host buffer the CPU-side weights land in
  as device memory), so the Vega runs only the MTP draft.

The built-in display GPU always respects two guards, deliberately different:
`--fit` packs the model into `FIT_CAP` (default 4600 MiB) via a `-fitt` margin
of `vram_total - FIT_CAP`, and `scripts/guard.py` only `SIGKILL`s at the higher
`CAP` (default 5500 MiB; 6500 on the disk-spill path). The eGPU drives no
display, so it is not capped — only a small fit margin (`FITT_CUDA`, default
256 MiB) keeps it from filling the card. `guard.py` enforces a second limit on
RAM — `MemAvailable` above `MIN_AVAIL` (default 2048 MiB) — because there is no
swap, no cgroup limit and no systemd-oomd here, so the kernel OOM killer is
otherwise the only backstop and it takes the model. On the 27B path MTP
speculation is on by default, its draft head on the Vega 10. The 27B is
CPU-bound (only a fraction of its 64 layers fit in VRAM), so generation is
2-6 t/s. Everything below is this config's measurement history; the 27B
remains the better daily driver when prefill latency matters — the Swift
spill wins on generation speed and parameter count, and loses on every
context change.

## Result

Every number below is measured on this machine and reproduced in
[`RESULTS.md`](RESULTS.md), which also records the runs that failed and why —
including six conclusions that earlier, load-contaminated measurements got wrong.

| lever | setting | evidence |
|---|---|---|
| runtime | llama.cpp @ `46eb174` (was `dd099a6`, upgraded 2026-11-20 for Inkling 2 Mini's `inkling2_loop` arch, #32694), Vulkan/RADV | no ROCm/HIP on Vega 10 — Vulkan is the only GPU compute path |
| model | **`models/Inkling-2-Mini-IQ4_NL.gguf`** (default) | 17.6 GB, `general.architecture` `inkling2_loop` (#32694). 26.4B total / ~3B active per token: 24 physical layers (the middle 12 run 3×, 48 visits), 128 experts × 8 active, expert intermediate 1152. Experts are 14.7 GiB of the file (layers 0–19 IQ4_NL, 20–23 Q8_0), non-expert 1.69 GiB at Q8_0. KL vs BF16 on wikitext-2: 0.0095 (95.5 % same top token). See `RESULTS.md`, "Inkling 2 Mini" |
| model (27B) | `models/Qwen3.8-27B-UD-Q4_K_M.gguf` | 16.46 GB. `general.name`/`general.basename` are `Qwen3.8-27B`; llama.cpp prints `qwen35` in benchmark tables because the GGUF's `general.architecture` is the Qwen3.5 one — same architecture, later model. Smaller quants are *faster* — Q2_K_XL offloads 20 layers vs 12 and gains +52 % generation — but cost +61 % perplexity. See `RESULTS.md` |
| `-lm` | **`mmap`** | `dio` is 46.10 vs 36.15 t/s prompt at 128k, but it puts the CPU-side weights in the Vulkan *host* buffer type (GTT, unreclaimable system RAM): **22.8 GB vs 6.6 GB of `MemAvailable` drop**, 2 interleaved reps each. The old "~40× lighter RSS" reading measured RSS, which cannot see GTT. `LM=dio` restores the prompt throughput when RAM is free |
| `-ngl` | **fit-derived** (was 10 on the Vega-only path) | ~252 MiB client VRAM per layer; 10 beats 8 on both axes, 2/2. `--fit` picks it from live free VRAM now — but only when there is a second device to fit against: on the Vega-only path it converges to 0 layers, because it counts the Vulkan host buffer the CPU-side weights land in as device memory |
| `--fit` | **on (always)** | llama.cpp's own fitter re-derives `-ngl`/`-ts` from live free VRAM with the cap as a `-fitt` margin: 28-30 layers at 128k, i.e. the shipped config to 2 MiB, or two layers (+4 %) faster — but it spends the ~1120 MiB drift reserve and its choice moves with desktop noise. That trade is why the measured formula used to be the default; with the eGPU optional (and no formula for the Vega-only path) `--fit` is the only strategy that works for both. `NGL=`/`TS=` pins the layer count and turns `--fit` off |
| `-b`/`-ub` | **2048/512 (default)** | 70.26 vs 59.09/45.06/29.48 t/s prompt; smaller batches buy VRAM, not speed. At 128k the cap pins it from above too: `-ub 1024` breaches (killed before health), `-b 4096` alone changes nothing (37.04 vs 36.95 t/s) |
| `-tb` | `= -t` (default) | batch threads 8/12/16 measure 36.95/36.96/36.24 t/s prompt at 128k — equivalent, like `-t` itself |
| CPU affinity | off (default) | `--cpu-strict 1 -Cr 0-7` is −3 % generation, `-Cr 0-15` −38 %; un-pinned placement is fastest |
| KV cache | **`q4_0/q4_0` + `-fa on`** | free at depth 0 (all five dtypes within 3 %), **+9.6 % generation** at depth 8192; `q8_0/q8_0` is the balanced alternative |
| flash attn | `-fa on` with a quantized V cache | `-fa off` aborts: `quantized V cache requires flash_attn to be enabled` |
| threads | `-t 8` | Vega-only: 4–12 equivalent, 16 is ~8 % worse. Split: **8** beats 12 by 3 % and 6 by 13 % — the CPU work left is on the serial path, so fewer threads do not help |
| MTP draft chain | `--spec-draft-n-max 6 --spec-draft-p-min 0.5` | llama.cpp defaults to `3` and `0.00`, which stops the chain on length and never on confidence. Sweeping them is worth **+18 % generation** where drafts land and nothing where they do not (2 interleaved reps, `bg_cpu_pct` ≤ 10). `-n-max 14` measures **+29–45 %** on high-acceptance content but **−13 %** on low, and **does not load at 128k at all** — it is a 32k option. It also costs the 1070 VRAM (`n_outputs_max` scales with the chain): 7677 → **8013 of 8192 MiB**, which is why the shipped layer count dropped 28 → 26 to keep the reserve. `DNMAX=`/`DPMIN=` override |
| MTP | `--spec-type draft-mtp -md models/mtp-Qwen3.8-27B-Q4_0.gguf -devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0` | **+97.8 % generation** on the Vega-only path (1.719 → 3.400 t/s), and **+38 %** on the two-GPU 128k split once the draft head runs on the **Vega 10** rather than the CPU (4.509 → 6.224 t/s). The largest lever on this host. Its win is content-dependent — +9 % to +132 % — because it is set by draft acceptance (26 % to 98 % on two prompts from the same document). Now the `serve.sh` default |
| n-gram speculation | **off** — `ngram-simple` is a loss | retested on the content it exists for (output is a verbatim copy of a file in the context, 100 % of drafts accepted, 2 reps): MTP + `ngram-simple` **5.31** t/s and `ngram-simple` alone **5.05** against MTP alone **6.81**. Long drafts buy 8.6 accepted tokens per step at 1.9 s/step where MTP buys 2.8 at 0.56 s — the shape is wrong for a split whose CPU stage owns 33 of 65 layers |
| context checkpoints | **on — shipped default `-ctxcp 32 -cms 8192`** | a mid-transcript rewrite resumes from a checkpoint on the chat path: at 12.2k depth it re-prefilled **3952 of 12214** tokens (3.1×, 318 s → 111 s) at the shipped setting, and `-cms 2048` is 3.4× on a 6.6k transcript where the default's 8k spacing leaves no checkpoint before the divergence. Only fires when the request carries chat message delimiters — `/v1/chat/completions` does, a raw `/completion` does not, which is why the older "compaction pays full price" measurement was wrong |
| slots | **`-np 2`** | a second agent (or subagent) makes progress instead of queueing. On the split that is fairness, not throughput (two concurrent 1135-token requests take 100.0 s wall together against 91.4 s serialized) at +160 MiB of the 1070's compute buffers (NVIDIA 7701 vs 7541); on the Vega-only path it *is* throughput, ×1.4-1.5 in total (1.02 → 1.47/1.52 t/s generation on prose) with each stream at ~0.8 of solo. Either way it **halves the per-slot context** (`-c` is a shared pool: 131072 / 2 = 65536, which is what pi's `contextWindow` must say). `-np 4` is worse on both axes on the Vega-only path (total 1.67 vs 1.97 t/s, 0.42 per stream, prefill 7-9 vs 33 t/s) and on the split it fits at load (NVIDIA 8093) but leaves 32768/slot and has aborted a real request in `ggml_cuda_pool_vmm::alloc`; a third session round-trips through two slots and resumes from the host prompt cache in ~5 s rather than re-prefilling. See `RESULTS.md`, "Several sessions at once" |

**MTP speculation is the one large win — it more than doubles generation
throughput, and where its draft head runs decides how much.** Everything else is
worth single digits to tens of percent. Its *chain length* is the last thing on
that path that was untuned: upstream stops at 3 drafts per step and never on
confidence, and 6 with a 0.5 confidence floor is +18 % where drafts land. The
binding constraint is that **only a few of the 64 layers fit in VRAM** — 28-38
with the eGPU attached, and none at all on the Vega-only path, where `--fit`
converges to `offloaded 0/66` — so the model stays CPU-bound and desktop CPU
load directly sets throughput.

**A second, exhaustive pass confirmed the shipped configuration is the
fastest measured on this host** — see RESULTS.md "A second pass". The step time
is ~900 ms of target verification plus a cheap ~27 ms draft; the verification
scales with the verified batch but *not* with CPU frequency (forcing the CPU's
EPP to `performance` raised the generation-phase clock 3.64 → 4.10 GHz with
flat throughput), so the CPU is memory/latency-bound, not clock-bound. That
rules out the privileged levers (RAPL PL1 raise, EPP) as well as every draft
variant tried (Q2_K/Q4_0 outputs, moving the draft to the 1070, longer chains
at `-ngl 24`) — each lost to the shipped q3_K-output draft on the Vega. The
Vega runs pinned at its 852 MHz base clock during inference (bursty load never
ramps it); forcing `power_dpm_force_performance_level = high` is a small,
privileged, optional gain. A smaller trunk quant (Q2_K_XL) at the split buys a
large prefill win (pp 59 vs 34 t/s) but *loses* generation (4.96 vs 6.38 t/s):
the CPU's Q2_K verify kernel costs more per layer than the byte savings gain.
The verification pass is the whole story — it scales with the verified batch
and nothing else moves it.

Two serving-path results are worth knowing before tuning anything else. **The
desktop is a first-class tunable** — it currently holds ~1.4 GiB of the Vega
(plasmashell 487, firefox 331, claude-desktop 254, ghostty 250 MiB), and the
split's display footprint moves in *steps* of ~343 MiB (one Vega layer, i.e.
7 `-ngl`), so that is roughly one rung of headroom sitting in the compositor and
two browsers. It is also why `--fit` is the default: the fit sees the desktop
in `free` and gives up layers to hold the cap, so the config is
baseline-independent rather than under-provisioned. When the display is tight
the rung to drop to is `-ngl 26`, not 24: measured, 24 and 26 cost the display
the same and 26 keeps two more layers on the 1070. And **compaction
does resume from a context checkpoint, on the chat path only**: mid-prompt
checkpoints are gated on `message_delimiters`, which the differential autoparser
supplies for every `/v1/chat/completions` request and which a raw `/completion`
prompt lacks, so the earlier "compaction pays full price" measurement described
the probe rather than the model. Measured, the shipped `-cms 8192` already takes
a mid-transcript rewrite at 12.2k depth from a 12214-token re-prefill to **3952**
(3.1×), and the bound it sets — `-cms` tokens back from the divergence — is what
turns a 73-minute 130k re-prefill into ~3.5 minutes.

Best measured figures: **74.41 t/s prompt and 2.01 t/s generation** (`-ngl 10`,
`-lm dio`, shallow context), rising to **3.40 t/s generation** with MTP at
`-ngl 8`.

**With the Thunderbolt eGPU attached, `serve.sh` splits one model across both
GPUs and runs MTP speculation on top, with the draft head on the Vega 10** — 28
layers at a 128k pool and 38 at 8k with MTP on (`MTP=0` restores the 32/40
split); the default `-np 2` divides that pool into two 64k slots — which is +28 %
generation over the 1070 alone and roughly triples the offloadable layer count
(40 vs 12). The eGPU is optional: without it `serve.sh` falls back to the Vega
10 alone, which offloads **no trunk layers at all** — `--fit` counts the
CPU-side weights, which llama.cpp allocates in the Vulkan host buffer type, as
device memory, so it converges to `offloaded 0/66` at both 128k and 32k and the
Vega runs only the MTP draft. Pinning `-ngl` does offload, but at 128k with MTP
on the budget is thin: 2 layers peak at 4579 MiB of system VRAM, 4 at 5301, and
6 at 5876 — over the 5500 MiB guard cap. `NGL=` pins it anyway.

The draft head is the newest lever: it is a *serial* forward pass, so with 26+
trunk layers offloaded the CPU is the bottleneck and the 1070 has no room to
take it — but the Vega 10 does. Measured at 128k, `data/long_prompt.txt` (5246
tokens), 64 tokens out, two interleaved reps each:

| arm | prompt t/s | generation t/s | client MiB |
|---|---|---|---|
| no speculation | 39.21 | 2.681 | 2174 |
| MTP, draft on the CPU (`-ngld 0`), `-ngl 28` | 36.17 | 4.640 | 2528 |
| MTP, draft on the Vega, `-ngld 1` | 36.79 | 5.67 | 3151 |
| **MTP, draft on the Vega, `-ngld 99`** | **36.90** | **6.22** | 3384 |

A genuine 128k context runs at **1.19 t/s generation and 29.8 t/s prompt**
(73-minute prefill) without MTP, inside the display-GPU cap. MTP's benefit is
**content-dependent — +9 % to +132 %** on this host, set by how often the draft
is accepted (26 % to 98 % across two prompts from the same document), and it is
unmeasured at 130k depth. See [`RESULTS.md`](RESULTS.md).

## Prerequisites

Three things are deliberately not committed (see `.gitignore`): the model weights
(50 GB), the vendored llama.cpp checkout (which carries its own `.git`), and the
unpacked shader tooling.

```
# 1. pinned llama.cpp (upgraded 2026-11-29 to 33aeb17f for DSpark
#    speculative decoding, #32218; b12628 the same day for the Inkling
#    Vulkan shader fusions — see Build; 2026-11-20 added Inkling 2 Mini's
#    inkling2_loop arch, #32694; 2026-11-15 the MoE expert cache)
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout 33aeb17f85869279e3821f746bc645357139bc2c
# the shader-fusion tree (b12628 + fusions, one commit) is persisted at
# https://github.com/znation/llama.cpp branch inkling-vkopt-b12628; build.sh
# applies the fusion patch ONLY at that pin (it does not port to 33aeb17f
# yet — upstream refactored the Inkling graph in between)

# 2. Vulkan shader tooling, without root — no glslc/libshaderc system-wide
mkdir -p tools/pkg tools/local && cd tools/pkg
apt-get download glslc libshaderc1 spirv-headers
for d in *.deb; do dpkg-deb -x "$d" ../local/; done
cd ../..

# 3. models
mkdir -p models
./scripts/dl_smaller.sh                          # Qwen3.8-27B Q4_K_M + optional extra quants + the vision projector (mmproj)
# the default model:
./scripts/dl_parallel.sh "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf" models/Inkling-2-Mini-IQ4_NL.gguf 16
./scripts/dl_parallel.sh "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-BF16.gguf" models/mmproj-Inkling-2-Mini-BF16.gguf 8
# the DSpark drafter (speculative decoding, 0.4 GB):
./scripts/dl_parallel.sh "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0.gguf" models/dspark-Inkling-2-Mini-Q8_0.gguf 8
```

## Build

```
./scripts/build.sh                  # Vulkan only (the Vega 10)
GGML_CUDA=ON ./scripts/build.sh     # add the NVIDIA backend for the eGPU
```

`third_party/llama.cpp` is never patched by hand; the one missing SPIRV include is
worked around caller-side with `-isystem tools/local/usr/include`. The one
exception is applied by `build.sh` itself, idempotently:
[`scripts/patches/inkling2-vulkan-opt-b12628-combined.patch`](scripts/patches/inkling2-vulkan-opt-b12628-combined.patch)
(vendored from [alphawavesolutions-io/inkling2-vulkan-opt](https://github.com/alphawavesolutions-io/inkling2-vulkan-opt),
MIT) — 10 fused Vulkan shaders for Inkling's custom ops (SSM_CONV_DECODE,
DEPTH_MIX, CONTROL_DOWN/UP, REL_BIAS_MASK, SITU, TOPK_MOE, …), cutting GPU
dispatches per token from 7,145 to 1,881. Measured on this box's Vega (GCN5,
gfx900, experts on CPU via `-cmoe`): **decode 5.6 → 7.0–7.6 t/s (+26–30%),
prefill +4% at 4.7k / +15% short**, coherent output; upstream (RDNA 3.5)
measured +26–33% decode, bit-exact short outputs. The pin moved 46eb174 →
b12628 for this (the patch targets b12628 exactly).

With `GGML_CUDA=ON` the host compiler is pinned to `g++-13`, because CUDA 12.4
rejects gcc 14 — `nvidia-cuda-toolkit` already depends on `g++-13`, so it is
present. Both backends end up in one binary and `-dev` selects between them.

## Run

```
./serve.sh                       # Inkling 2 Mini IQ4_NL default (:8080)
                                 #   two 32k slots (CTX=65536 NP=2, -sps 0.95: one warm
                                 #   slot per agent) + DSpark drafter on the Vega
                                 #   (solo 11.1 t/s, 2-stream aggregate 13.7; ~4341 MiB peak)
                                 #   no eGPU:  dense weights on the Vega; CPU if VRAM is short
                                 #   eGPU on:  -ngl 99 -cmoe on the 1070 alone (unmeasured, verify)
CTX=131072 NP=2 NGLD=0 ./serve.sh  # two 64k slots, CPU drafter (aggregate 12.1 t/s) —
                                   #   the 64k-per-agent rung
CTX=65536 NP=1 ./serve.sh        # one 64k slot + GPU drafter (solo 12.8 t/s)
CTX=65536 NP=1 NGLD=0 ./serve.sh # gaming-proof rung: one 64k slot, CPU drafter (~2741 MiB) —
                                 #   survives the heavy-desktop baseline that breaches the default
MOE_CACHE_MIB=1024 ./serve.sh    # eGPU only: hot-expert VRAM cache (measured 3x SLOWER on the Vega)
NGL=0 ./serve.sh                 # (Inkling or Swift path) pure CPU, zero model VRAM — gaming-proof rung
MODEL=models/iq3s/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf ./serve.sh  # Swift disk-spill (previous default)
MODEL=models/Qwen3.8-27B-UD-Q4_K_M.gguf ./serve.sh   # the 27B split
```

The disk-spill default serves text only (no Swift mmproj is fetched). The 27B
path is a VL-class model: the text GGUF carries no vision encoder — it ships
as a separate projector (`models/mmproj-Qwen3.8-27B-F16.gguf`, fetched by
`dl_smaller.sh`), and `serve.sh` serves it by default with the encoder on the
CPU (`--no-mmproj-offload`). Text-only traffic therefore stays 100 % on the GPU;
only image input pays a CPU vision-encode. Set `MMPROJ_OFFLOAD=1` to move the
encoder to the GPU instead. Image input works through the OpenAI-compatible
`/v1/chat/completions` (`image_url` content parts); set `MMPROJ=` to serve
text-only.

On the 27B path the server always runs llama.cpp's own `--fit on` with a
`--fit-target` (`-fitt`) — the layer count is derived from live free VRAM,
never by hand. (The disk-spill path pins `-ngl 99 -cmoe --fit off` instead:
the fit cannot see the expert split.) Two
guards, deliberately different: the fit packs the model into `FIT_CAP` (default
4600 MiB), so the display GPU leaves `vram_total - FIT_CAP` free (`FITT`,
3576 MiB here) — because the fit sees the desktop's usage in `free`, that holds
the fit budget regardless of desktop drift — while `scripts/guard.py` only
`SIGKILL`s at the higher `CAP` (default 5500 MiB). The 900 MiB gap is
**desktop-drift tolerance, not model headroom**: the model footprint is fixed at
load (KV and compute buffers are preallocated; measured **+34 MiB** transient
under a real 8045-token prefill), so the gap is how far the desktop may grow
after load before the guard fires. The eGPU drives no display, so it is not
capped — only a small fit margin (`FITT_CUDA`, default 256 MiB) keeps it from
filling the card.

`guard.py` enforces a second, independent limit: **`MemAvailable` must stay above
`MIN_AVAIL` (default 2048 MiB)**, or it kills the server itself. There is no
swap, no cgroup limit and no systemd-oomd on this box, so the kernel OOM killer
is otherwise the only backstop — and it takes the largest process, which is
always the model. `serve.sh` also refuses to start when `MemAvailable` is below
`MIN_AVAIL + 8192` (mmap) or `+ 24576` (dio), rather than discovering it two
minutes into a 16 GB read. Both numbers are env-overridable (`MIN_AVAIL=`,
`NEED_MIB=`).

The load mode is the RAM lever, and it is not a throughput knob: `-lm mmap`
(default) leaves the CPU-side weights as a reclaimable file mapping, while
`-lm dio` reads them into the Vulkan host buffer type — GTT, unreclaimable
system RAM. Measured at 128k, `dio` drops `MemAvailable` 22.8 GB against
`mmap`'s 6.6 GB, for ~21 % more prompt throughput. `LM=dio ./serve.sh` when the
box has room.

On the 27B path the default is `CTX=131072` with `-np 2` → **two 65536-slots**.
The 27B is CPU-bound (only a fraction of its 64 layers fit in VRAM), so
generation is 2-6 t/s; the desktop baseline sets how many layers the fit can
keep on the Vega, and the eGPU roughly triples the offloadable layer count
(40 vs 12). `NP=2` halves the pool per slot but buys fairness for concurrent
agents. On the disk-spill default the pool is `CTX=16384` with `-np 1` → **one
16384-slot** — a second slot would double the expert working set and thrash
the page cache, so concurrency is deliberately 1; raise `CTX=` for more depth
at ~6 min of prefill per 5k fresh tokens.

The local model's entry in both clients tracks the serving default: pi in
`~/.pi/agent/models.json` and omp in `~/.omp/agent/models.yml` now name
`Inkling-2-Mini` with `contextWindow: 32000` (a 32k slot less some
headroom, text and image input). omp needs
the explicit override because its auto-discovery of `http://127.0.0.1:8080`
otherwise takes the server's raw per-slot context as both the window *and* the
output budget. The cloud model
(`huggingface/deepseek-ai/DeepSeek-V4.1-Flash:deepinfra`) remains available via
`--model`. The two tumwater fleets on this box name it as their free
`fallback`, which is the pair the docs' backend guide recommends (a budgeted API
primary, the cost-n/a local model behind it).
`serve.sh` passes `-a Swift-1.5-Qwen3.8-Flash-Next` so clients see a stable
model id instead of the .gguf path; the alias is advisory — llama-server
ignores the request's `model` field, so a client still sending an older id
works.

`serve.sh` prints the configuration it picked, including whether the eGPU was
detected. The eGPU is optional: when `/dev/nvidia0` is present and the binary
was built with CUDA, `serve.sh` splits across `CUDA0,Vulkan0`; otherwise it
falls back to `Vulkan0` alone (the Vega 10 plus the CPU).

The layer count is never chosen by hand: `serve.sh` always runs llama.cpp's
own `--fit`, which derives `-ngl` and the tensor split from live free VRAM per
device, with the display cap encoded as a `-fitt` margin (`vram_total -
FIT_CAP` on the Vega, so it is baseline-independent). Measured at 128k it picks
28-30 layers on the two-GPU split — the same config the old measured formula
(`32 - (CTX-32768)/16384` with MTP) reached to 2 MiB, or two layers faster —
but it spends the ~1070 MiB drift reserve and its choice moves with a few MiB
of desktop noise. That trade is why the formula used to be the default; with
the eGPU now optional (and no measured formula for the Vega-only path), `--fit`
is the only strategy that works for both. Setting `NGL=`/`TS=` pins the layer
count and turns `--fit` off (llama.cpp aborts rather than honour either). See
[`RESULTS.md`](RESULTS.md) for both tables.

**With `NGL=`/`TS=` set, read the printed baseline before trusting `-ngl`.**
The desktop is the other tenant of this GPU and its footprint drifts (measured
746–2188 MiB within one hour). `-ngl 12` fits at 765 MiB and breaches at 1114;
10 fits at 785 and breaches at 1592; 8 survives a loaded desktop. `--fit` (the
default) gives up layers automatically to hold the cap, so it needs none of
this arithmetic.

**MTP costs the 1070 compute buffer, so it trades against `-ngl`.** Measured:
with MTP on, `-ngl 32` at 128k aborts before load in `cudaMalloc` (`allocating
901.25 MiB on device 0`) and at 8k `-ngl 40` exits before health; the last
startable rungs are **30 at 128k, 36 at 32k, 38 at 8k**, all 1070-limited.
`serve.sh` derives two layers under those, because the probes peak at 5.2k depth
and the flash-attention workspace grows with context. On the Vega 10 alone MTP
was stricter still — it needed `-ngl 8` or lower and breached the display cap at
`-ngl 10` (measured twice) — which is why the Vega-only path (no eGPU) is slow
and `--fit` is what keeps it under the cap. Its win is also
configuration-dependent: **+97.8 %**
generation on Q4_K_M at `-ngl 8`, **+38 %** on the two-GPU 128k split with the
draft on the Vega, **+3.6 %** on Q2_K_XL at `-ngl 16` where the target is fast
enough that the draft becomes the bottleneck, and **+9 %** on a mid-document
continuation where only 26 % of drafts are accepted. `MTP=0` turns it off.

## Thunderbolt eGPU (optional)

The eGPU is optional: `serve.sh` uses it when present (splitting across
`CUDA0,Vulkan0`) and falls back to the Vega 10 alone otherwise. Three steps
were needed, in order.

**1. Driver + CUDA** (root):

```
sudo apt-get install -y nvidia-kernel-dkms libcuda1 nvidia-cuda-toolkit
```

This deliberately omits `nvidia-driver-libs`, which depends on
`libgl1-nvidia-glvnd-glx` and conflicts with the glvnd packages — installing it
would repoint GLX/EGL at NVIDIA and break the KDE session running on the Vega 10.
`nvidia-kernel-dkms` brings `firmware-nvidia-gsp`, so the nouveau firmware
package is not needed on this path.

**2. Enlarge the Thunderbolt bridge windows** — without this the card cannot be
driven at all. The kernel reserves only a **2 MB** hotplug window by default,
while a GTX 1070 needs 288 MB (256 MB BAR1 + 32 MB BAR3). The window never had a
chance, BAR1 was silently dropped, and the driver refused to initialise:

```
NVRM: BAR1 is 0M @ 0x0 (PCI:0000:46:00.0)
pci 0000:45:01.0: bridge window [mem size 0x12000000 64bit pref]: can't assign; no space
```

In `/etc/default/grub`:

```
GRUB_CMDLINE_LINUX_DEFAULT="quiet pci=realloc=on,hpmmiosize=64M,hpmmioprefsize=512M,hpbussize=32 iommu=pt"
```

then `sudo update-grub && sudo reboot`. The 256 MB BAR1 then lands in the 64-bit
window above 4 GB. Verify: `nvidia-smi` lists the card with 8192 MiB, and
`llama-bench --list-devices` lists both `CUDA0` and `Vulkan0`.

**3. Build with CUDA** — `GGML_CUDA=ON ./scripts/build.sh`.

### Gotchas worth remembering

* **`llama-bench` cannot measure a combined split.** Its `-dev` is a list of
  devices to benchmark *separately* — it loads the model once per device (two
  separate 5172 MiB buffers). Use `llama-cli` / `llama-completion` /
  `llama-server`, where `-dev` is a real device list. This cost two misleading
  attempts, including an apparent OOM that was just 44 layers on one card.
* **The taint message is not a fault.** `nvidia: module license 'NVIDIA' taints
  kernel` is the kernel flagging a proprietary out-of-tree module — it says
  nothing about the failure. The real errors were the `NVRM: BAR…` lines.
* **`-ts` does not behave as documented.** Requested `4,1`, measured layer counts
  land nearer 2:1, because non-layer tensors go to the primary device. Tune it
  against the two VRAM counters rather than trusting the ratio.
* **`-sm row`/`-sm tensor` are unavailable on this build.** A parallelized split
  would put both GPUs on every layer, prefill included — the one structural
  answer to the pipelined split's single-GPU-at-a-time prefill. It needs each
  backend to export `ggml_backend_split_buffer_type`, which only the SYCL backend
  does: `llama-completion -sm row` dies with `device CUDA0 does not support split
  buffers` before loading. Not a tuning problem.
* **The Thunderbolt link trains at 2.5 GT/s ×4** (PCIe 1.0, ~1 GB/s) where 8.0
  GT/s is available. This is *not* the bottleneck — per token only ~20 KB crosses
  the CPU↔GPU boundary. The 1070's weaker prefill is simply that the Vega 48 has
  ~2× its FP32 throughput.

## Inkling 2 Mini (default)

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(Thinking Machines Lab, 2026-11-20, Apache 2.0) is a **looped MoE**: 24
physical decoder layers where the middle 12 (layers 6–17) run **3× per
token**, so a token makes 48 layer visits with 24 layers' weights. Each
visit routes to **8 of 128 experts** (intermediate 1152, hidden 2304);
~26B physical parameters, ~3B active per token. Five of every six layers
are sliding-window (1024 tokens) with one full-attention layer, so the KV
cache is small even at 1M context (the GGUF declares 1048576). Vision
input ships as a separate projector. The `inkling2_loop` architecture
landed in mainline llama.cpp in
[#32694](https://github.com/ggml-org/llama.cpp/pull/32694); the pinned
runtime was upgraded to `b12628` for it and for the Vulkan shader fusions
(see Build). The GGUF is the official
[ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)
IQ4_NL (17.6 GB: experts of layers 0–19 at IQ4_NL, everything else Q8_0;
KL vs BF16 on wikitext-2 0.0095). The Unsloth root GGUFs use a different
looped layout that needs Unsloth's own build — not used here.

Measured (Vega-only, 8 threads, ctx 32768, ~900-token prompt, 128
generated tokens, one rep per arm; raw rows in
`results/inkling_ub_cache*.jsonl`):

| arm | prompt t/s | gen t/s | model VRAM |
|---|---:|---:|---|
| `-ngl 99 -cmoe`, cache 0, ub 256 | 39.9 | 6.13 | ~6.4 GiB + GTT spill |
| `-ngl 99 -cmoe`, cache 0, ub 128 | 30.3 | 6.46 | ~6.8 GiB + GTT spill |
| `-ngl 99 -cmoe`, cache 1024, ub 128 | 28.7 | **2.13** | ~6.4 GiB + GTT spill |
| … cache 1024, `-lm none` (pinned) | 28.2 | 2.13 | ~6.9 GiB |
| … cache 1024 + `--moe-cache-cpu-share 1.0` | 28.2 | 2.12 | ~6.9 GiB |
| `-ngl 0 -dev Vulkan0` (all weights CPU) | 25.9 | 5.61 | ~6.0 GiB + GTT spill |
| `-dev none` (pure CPU) — the `NGL=0` fallback | 24.8 | 5.62 | **0** |

Conclusions:

* **The looped graph fits the Vega only with `--no-op-offload`.** The table
  above predates that flag: without it, the GPU-assigned ops reserve a
  **7–8 GiB Vulkan0 compute buffer**, RADV spills into GTT, and `guard.py`
  kills it at load. With it, dense weights on the Vega peaked at 3505–3540
  MiB of system VRAM with 32k slots and beat pure CPU by ~14 % generation
  solo and ~13 % wall time at np2. Keeping looped layers' experts on the Vega
  too is faster again; the shipped default now picks up to two of them at
  launch from the free VRAM (`LOOP_LADDER`), see RESULTS.md "Inkling 2 Mini:
  Vega clocks" and "dense weights on the Vega".
* **The MoE expert cache loses on this host, decisively.** `--moe-cache-mib
  1024` costs 3× generation (2.13 vs 6.13–6.46 t/s) and the result holds
  with the host experts pinned (`-lm none`) and with
  `--moe-cache-cpu-share 1.0`. The upload path is not the bottleneck: the
  Vega's own expert-matmul throughput is below what the 8-thread CPU
  delivers, so computing the cache hits on the GPU costs more than the
  saved uploads win. Same conclusion as the Swift spill path. The cache is
  the right lever on a GPU whose expert matmuls outpace the CPU (an RTX-class
  card); here it is wired as `MOE_CACHE_MIB` and defaults to 0.
* **Generation is RAM-bandwidth-bound on the CPU rung.** A token touches
  ~1.7 GB of expert weights plus ~2 GB of dense weights (the looped core's
  are revisited three times): an estimated 22–25 GB/s of the 36 GB/s this
  machine measures. The earlier 9.5 GB/s figure counted experts only. That
  the dense half is small (1.26 GiB) is why moving it to the Vega helps.
* **eGPU rung unmeasured.** With the 1070 attached the path is
  `-dev CUDA0 -ngl 99 -cmoe` (uncapped, drives no display). The Vulkan
  reservation analysis does not transfer to CUDA, but 7–8 GiB of compute
  buffer + 1.26 GiB of non-expert weights + KV is at or over the 1070's
  8192 MiB — verify on first attach, drop to `NGL=0` if the load OOMs.
* **DSpark speculation is ON by default** (`MTP=1`, `SPEC_TYPE=draft-dspark`,
  drafter 0.4 GB on the CPU via `NGLD=0` — on the GPU it costs ~+1500 MiB
  device-side and breaches the 5500 cap; on the CPU only ~+480 MiB of
  DFlash feature buffers + draft KV, which the launch fit check now
  budgets). Measured 9.5–12.8 t/s decode vs 9.27 fused-no-spec / 5.6
  stock-no-spec, acceptance 0.61–0.86, mean 2.8–3.5 drafted tokens per
  verify, lossless. `MTP=0` disables. The fusion patch does not port to
  the DSpark pin yet (upstream refactored the Inkling graph); the two
  levers attack the same fixed cost and should compound once ported.
* **Parallelism buys little total throughput on the CPU rung — pinning
  buys none.** Measured with interleaved reps under real desktop load
  (`scripts/bench_inkling_np.py`, RESULTS.md "Inkling 2 Mini:
  parallelism"): aggregate generation is 2.08–2.76 solo vs 2.14–3.17 at
  np2 (the range is desktop-load dependent; np2 is equal to +15 % over
  solo) and ~2.4 at np4 — the CPU decode saturates, slots split the
  total. At a 32k
  slot, two agents progress at ~2.1–3.6 t/s each instead of queueing. The
  shipped default is **`CTX=131072 NP=2` — two 64k slots** (64k per agent
  is required; ~3410 MiB of the Vega, verified inside the 5500 cap at a
  light desktop; `CTX=65536 NP=1` at ~2741 MiB is the gaming-proof rung).
  np4 splits the same total four ways (~1.35 t/s per
  stream) and was unstable under desktop load spikes. `taskset` pinning
  to one SMT lane per core measured no effect either way (interleaved
  A/B, even within ~1 %) — shipped unpinned. Cross-agent prompt reuse:
  only exact-continuation turns are cheap (11 tokens / ~1 s); a divergent
  request re-prefills in full (RESULTS.md "Inkling 2 Mini: prompt
  cache") — `-sps 0.95` keeps each agent's warm slot instead of evicting
  it. The real lever for more total throughput is
  moving the expert matmuls off the CPU (the unmeasured eGPU rung) or a
  faster host.
* The chat template carries `reasoning_effort` (`none`…`max`). The server
  default is **`low`** (`EFFORT=` env, via `--reasoning-effort`): the
  template's own default is `high` (0.9), at which short `max_tokens`
  budgets can end entirely inside thinking and return empty content —
  measured on the shipped config. Clients override per request; note the
  per-level behavior was only spot-checked (the `none`/`high` override
  tests ran under an unrelated heavy compile load and were inconclusive
  beyond "the override reaches the template"). Sampling wants temperature
  1.0, no truncation.
* **Keep `reasoning_effort` constant within a conversation.** The effort
  line sits near the START of the rendered prompt, so a client that
  switches effort per request invalidates the entire prompt cache —
  every turn re-prefills (measured upstream on the same arch; consistent
  with our cache mechanics). pi/omp map thinking levels per request: pick
  one level per session and stay on it.
* **Compaction: append, don't restart.** When a harness summarizes a full
  session, send the summary request as a continuation of the live context
  ("summarize the conversation above") rather than a standalone
  "Summarize this transcript: …" prompt — the prefix cache then reuses
  ~99% of the KV (measured upstream: compaction 96 s → 16 s) instead of
  re-prefilling everything. Cap the summary's thinking
  (`reasoning_budget_tokens: 32`) and keep `tool_choice: "none"`;
  changing `reasoning_effort` for the summary request also breaks the
  reuse (see previous bullet). Recipe and reference pi/opencode adapters:
  [inkling2-vulkan-opt `compaction/`](https://github.com/alphawavesolutions-io/inkling2-vulkan-opt/tree/main/compaction).

## Disk-spill MoE (previous default)

A model far larger than RAM+VRAM can run here by keeping its experts on the
CPU as `mmap` pages and streaming them from the NVMe — measured, not
projected: the **IQ3_S tier of
[ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)**
(83.74 GB, ~200B-param MoE, 10+1 of 512 experts active per token) runs at
**3.38 t/s generation / 9.8 t/s prompt** with `-cmoe -ngl 0 -lm mmap` — pure
CPU inference, 2.3× the 27B Vega-only path's generation, and the model holds
**zero VRAM**, so the desktop (including gaming) never competes with it.
Prefill is the price: the first pass over a context streams the whole 84 GB
(~10-15 t/s, degrading with depth — ~1 h per 32k fresh tokens). The new
upstream MoE expert cache (`--moe-cache-mib`) **hurts** on this host — VRAM
pressure and upload churn cost more than CPU expert compute saves; do not
enable it. GPU layers are available via `NGL=`: 80/60 keep ~5.1 t/s
generation at ~5.7 GiB of system VRAM (light desktop only — the 128k probe
also showed system VRAM growing ~650 MiB during deep prefill and breaching a
7600 MiB cap at 31k depth, so GPU-resident spill configs are capped by the
display, not by choice). Full tables and the reproduction scripts:
`RESULTS.md` "Disk-spill MoE", `scripts/bench_iq3s.sh`,
`scripts/bench_ngl_spill.sh`. Shards live in `models/iq3s/`
(`scripts/dl_parallel.sh` downloads with parallel HTTP ranges). This is the
serving default as of 2026-11-15; the 27B remains the better choice when
prefill latency or image input matters (`MODEL=models/Qwen3.8-27B-UD-Q4_K_M.gguf
./serve.sh`).

## Harness

| script | purpose |
|---|---|
| `scripts/build.sh` | configure + build llama.cpp with Vulkan, pinned revision |
| `serve.sh` | launch `llama-server` under the VRAM cap and the RAM floor |
| `scripts/guard.py` | VRAM/RAM watchdog + measurement: display-GPU VRAM, per-DRM-client VRAM, NVIDIA VRAM via NVML, `MemAvailable` (the only counter that sees the weights), RSS, `cpu_busy_pct`, `bg_cpu_pct` |
| `scripts/bench.py` | `llama-bench` sweeps: `ngl`, `kv`, `fa`, `depth`, `ctx`, `threads`, `batch`, `load`, `nkvo`, `nopo`, `quant` |
| `scripts/mtp_ab.py` | MTP A/B over HTTP, with `--server-extra` for arbitrary flags. Arms: `base`, `mtp-sidecar` (CPU draft), `mtp-sidecar-qkv`, `mtp-draftgpu` (`--draft-dev`/`--ngld-gpu`, the Vega-draft arm), `mtp-nomd` |
| `scripts/split_fit.py` | fit probe for the two-GPU split — `llama-bench` cannot do it. Sweeps `-ngl`/`-ts`, loads, issues one real completion, reports both GPUs' peaks. `--autofit` omits `-ngl`/`-ts` and drives llama.cpp's own `--fit` (`-fitt` margins) instead |
| `scripts/quant_compare.sh` | quant offload ceiling + throughput + perplexity |
| `scripts/wait_idle.py` | block until a workload's CPU — or the whole host's — goes quiet |
| `scripts/gguf_head.py` | read GGUF metadata from a local file or a remote URL without downloading it |
| `scripts/ckpt_probe.py` | context-checkpoint/compaction probe — one prompt, then the same prompt with a block rewritten, and the `prompt_n` that comes back; `--mode chat` sends the `message_delimiters` a chat request carries, `--mode raw` is the bare `/completion` probe that made the old "compaction pays full price" measurement look like a model property |

Five measurement traps this harness exists to catch, each of which produced a
wrong answer before it was caught:

* **Throughput here is CPU-bound** (54 of 64 layers run on the CPU), so
  background load scales it directly. Every result carries `bg_cpu_pct` — the
  CPU busy % of all cores *excluding* the guarded tree.
* **Contended numbers are wrong by 3–8×, not by percent.** Repeats of the
  identical `-ngl 8` arm spanned 4.6×, and a background indexer depressed
  generation 6×. Six claims in earlier drafts were load artefacts — including
  "generation collapses with depth" and "`-t 12` halves generation". Interleave
  A/B arms and gate on `wait_idle.py --system`.
* **A just-exited arm's DRM client lingers for seconds.** `bench.py` settles
  VRAM before every *arm* and every *stage* and requires it to be inside the cap,
  or the next stage reads a phantom baseline and `guard.py` kills all of its arms
  at 0 s.
* **RAM is the binding constraint, not VRAM.** `/tmp` was a 20 GB tmpfs filled to
  19 GB by other sessions — non-evictable memory on a 39 GiB box with no swap.
  Run one model load at a time and check `MemAvailable` first. **`MemAvailable`
  is the only honest counter**: the CPU-side weights live in the Vulkan *host*
  buffer type (GTT) under `-lm dio` and in a file mapping under `-lm mmap`, so
  neither RSS nor the VRAM counters see them. Measured at 128k, Q4_K_M, `--fit`,
  full flag set: `dio` drops `MemAvailable` 22.8 GB with RSS 2.6 GB; `mmap`
  drops 6.6 GB. The old "`dio` peaks at ~300 MiB RSS" reading was measuring the
  one number that cannot see the weights.
* **The probe's API surface picks the code path.** Mid-prompt context
  checkpoints are gated on `message_delimiters`, which only a chat request
  carries, so a raw `/completion` prompt can never exercise them — the
  "compaction pays full price" measurement described the probe, not the model.
  The clients post to `/v1/chat/completions`; `scripts/ckpt_probe.py --mode chat`
  is the probe that matches them.
