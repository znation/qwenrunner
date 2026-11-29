# qwenrunner — measured results

All numbers were measured on this host, serially, through `scripts/guard.py`
(hard VRAM cap enforced by measurement). Nothing is extrapolated unless it says
so.

Sections marked **[clean]** were taken while the host was idle
(`bg_cpu_pct` < 10 %). Anything measured under load is marked **[loaded]** and
its absolute rates should not be quoted — see "Method" for why that distinction
carries most of the weight in this file.

## Host

| | |
|---|---|
| CPU | Intel i9-9900K, 8c/16t |
| RAM | 39 GiB, **swap 0** |
| GPU | AMD Vega 10 [Radeon Pro Vega 48], `03:00.0`, `amdgpu` |
| GPU compute path | Vulkan / RADV (Mesa 25.0.7), apiVersion 1.4.305 — **no ROCm/HIP** |
| VRAM total | 8176 MiB (shared with the desktop compositor) |
| `RLIMIT_MEMLOCK` | 8 MiB soft **and** hard — cannot be raised unprivileged |

## Build

llama.cpp pinned at `dd099a6bf30c50627f6ae18915fbb687539a704d` (upstream
master, 2026-11-15; upgraded from `aa5e0092` 2026-10-07 for the MoE expert
cache — 926 commits, all `serve.sh` flags verified present at the new pin,
and the 27B default re-smoke-tested end to end: load, MTP draft on the Vega,
4.5 t/s generation with 74–100 % draft acceptance), built with Vulkan **and
CUDA** (`GGML_CUDA=ON`, sm_61 for the eGPU), `GGML_NATIVE=ON`,
`LLAMA_CURL=OFF`. `scripts/build.sh` reproduces it. The pinned checkout is
never patched; the one missing SPIRV include is worked around caller-side
with `-isystem tools/local/usr/include`.

`glslc` + `libshaderc.so.1` + `spirv-headers` were extracted from Debian
packages into `tools/local/`.

## Method: what makes a measurement here trustworthy

This host cannot be benchmarked naively, and learning that was most of the work.

* **Throughput is CPU-bound.** At `-ngl 10`, 54 of 64 layers still run on the
  CPU, so background load scales throughput directly. Every result carries
  `cpu_busy_pct` (all cores, benchmark included) and `bg_cpu_pct` (all cores
  *excluding* the guarded process tree).
* **Contended numbers here are wrong by 3–8x, not by percent.** Repeats of the
  *identical* configuration spanned 4.6x, and a background indexer holding
  3–10 of 16 cores depressed generation 6x. Six conclusions in earlier drafts of
  this file were load artefacts and are corrected below with the clean figure.
* **A just-exited arm's DRM client lingers for seconds.** Sampling the baseline
  in that window made a whole stage look already over the cap and `guard.py`
  killed every arm at 0 s. `bench.py` now settles VRAM before every *arm* and
  every *stage*, requiring the reading to be stable *and* inside the cap.
* **Gate on `python3 scripts/wait_idle.py --system --idle-cores 3 --hold 30`.**
  A process-name gate is not enough — the load moved from one named job to
  another during this work.
* **RAM, not VRAM, is the other constraint.** `/tmp` was a 20 GB tmpfs filled to
  19 GB by other sessions; four back-to-back model loads OOM-killed a run. Run
  one load at a time and gate on `MemAvailable`, which is the only counter that
  sees the weights — see "Model load mode" below.

### Corrections made from clean data

| earlier claim (loaded) | clean measurement |
|---|---|
| generation collapses with depth — 0.18 t/s at 8192 | **1.53 t/s**; the 0.18 was a 6x load artefact |
| `-t 12` halves generation | **1.99 t/s**, equal to `-t 8` |
| `-t 16` collapses to 0.14 t/s | **1.86 t/s** — ~8 % worse, not catastrophic |
| prompt saturates at `-ngl 8` | flat to rising: **74.41 at 10** vs 74.00 at 8 |
| `-lm` non-mmap modes are ~60 % faster | **~12 % faster** (74.55 vs 66.32) |
| `-b 1024 -ub 256` beats the default | **default 2048/512 wins** (70.26 vs 59.09) |
| `-nkvo 1` costs 28 % generation | **no measurable difference** |
| MTP +55.6 % / −12 % / +120 % | **+97.8 %**, from an idle interleaved A/B |
| MTP +29 % at the split (2.73 → 3.52) | **+38 %** with the draft on the Vega (4.509 → 6.224); MTP's win is content-dependent, +9 % to +132 % |
| compaction pays full price (a rewrite re-prefills everything) | **it resumes from a checkpoint, but only on the chat path** — the old probe used a raw `/completion` prompt, which carries no `message_delimiters`, so no mid-prompt checkpoint could exist. 6630 → **1943** tokens of re-prefill at `-cms 2048` on a chat-shaped transcript, and 6630 → 6647 (i.e. nothing) at the shipped `-cms 8192` on a 6.6k prompt |
| `ngram-simple` chained onto `draft-mtp` "adds nothing" | **it is a 22 % loss** (5.31 vs 6.81 t/s) on the content n-gram speculation exists for — output that is a verbatim copy of the context, 100 % of drafts accepted, 2 reps |
| MTP's upstream defaults (`-n-max 3`, `-p-min 0.00`) are neutral | **they cost 18 %** where drafts land; `-n-max 6 -p-min 0.5` is a strict win and `-n-max 14` is worth +29-45 % on high-acceptance content |

## VRAM policy

Two different numbers, never subtracted across scopes:

* **`vram_peak_mib` (system counter)** — the cap source of truth, must stay
  ≤ 5000 MiB. Includes the desktop, whose baseline drifts (measured 746–2188 MiB
  within one hour, traced to Firefox video and `claude-desktop`). Read the
  printed baseline before interpreting any peak. Attributed per DRM client at a
  1790 MiB baseline: **plasmashell 487, firefox-esr 331, claude-desktop 254,
  ghostty 250 MiB**, ~56 MiB of everything else. The split's display footprint
  moves in steps of ~343 MiB (one Vega layer — see "The split's display cost is a
  staircase"), so that is roughly one rung of headroom sitting in the compositor
  and two browsers. The desktop is a first-class tunable here, and `serve.sh`'s
  warning fires at 1216 MiB precisely because the shipped 28-layer config is
  sized against a light one.
* **`client_vram_peak_mib` (per-DRM-client sum)** — the model's own footprint.
  The guarded child has no DRM client before it execs, so this baseline is zero
  by construction and the peak *is* the footprint. **This is the number to use
  for the `-ngl` rule** — it is baseline-independent and reproduced to within
  5 MiB across many runs.

### The safe `-ngl` is a function of the live desktop baseline

Client peaks, measured at `-d 0`, `-p 512 -n 128`:

| `-ngl` | client MiB | fits while baseline <= |
|---|---|---|
| 2 | 1522.2 | ~3480 MiB |
| 4 | 2049.7 | ~2950 MiB |
| 6 | 2551.2 | ~2450 MiB |
| 8 | 3039.4 | ~1960 MiB |
| 10 | 3540.9 | ~1460 MiB |
| 12 | 4014.6 | ~985 MiB |

**~252 MiB of client VRAM per offloaded layer** from `-ngl` 2 up; the first two
layers are nearly free (1522.1 → 1522.2), so never extrapolate below 2.
`-ngl 14` (~4530 MiB client) cannot fit at any baseline observed here.

Verified both ways: `-ngl 12` ran clean at a 765 MiB baseline (peak 4824.6 MiB)
and breached at 1113.8 MiB (peak 5117.6 MiB, killed 5 s in). **Do not hard-code
an `-ngl`** — read the printed baseline and let `guard.py` be the backstop.

### The split's display cost is a staircase, not per-layer

The `-ngl` 2-12 ladder above is the Vega-only path. With the eGPU split
(`-dev CUDA0,Vulkan0 -sm layer -ts 6,1`) the display footprint moves in *steps*,
because `-ts` hands the Vega whole layers at a 7:1 ratio, so the Vega holds about
`-ngl/7` of them. Measured at the shipped shape (`-c 131072 -np 2`, MTP with the
draft chain at 6, one run each, `results/ngl_staircase.jsonl`; the `safe baseline`
column is `5000 - client - 148`, where 148 MiB is the largest transient measured
above baseline+client when a real request runs):

| `-ngl` | client MiB | NVIDIA MiB | system peak | safe baseline ≤ |
|---|---|---|---|---|
| 24 | 2972.5 | 7169.3 | 4579.7 | ~1880 MiB |
| 26 | 2971.5 | 7689.3 | 4579.4 | ~1880 MiB |
| 28 | 3314.2 | 8013.3 | 4936.7 | ~1540 MiB |

* **24 and 26 cost the display exactly the same** (2972.5 vs 2971.5 MiB — both
  hold 3 trunk layers on the Vega) while 26 keeps two more layers on the 1070
  (7689 vs 7169 MiB). So when the display is tight **the rung to drop to is 26,
  not 24**: the same display relief for 2 layers offloaded instead of 4.
  `serve.sh`'s old advice, "Lower NGL= by 2-4", is wrong in one direction.
* **One Vega layer is worth ~343 MiB of the cap and the lever is 7 `-ngl` wide**,
  so the layer count is a blunt instrument for display pressure. The efficient
  dials are the KV pool (`-c`, `-np`), the draft's residency (1.3 GB on the Vega
  — see "MTP at the split") and the desktop itself (~1.4 GiB).
* **The default is safe only while the baseline is ≤ ~1540 MiB, and the observed
  drift is 746-2188 MiB.** At the 1483 MiB measured during this work it peaks
  4794.1 MiB — 206 MiB of margin — and at the 1808 MiB measured an hour earlier
  the same config would have peaked ~5120 and been killed. This is the failure
  `serve.sh` warns about rather than prevents.

### The draft chain spends the 1070's reserve

`n_outputs_max` scales with `--spec-draft-n-max`, so the chain length costs the
*1070*, not the display. At the shipped shape, one run each
(`results/ngl_staircase.jsonl`):

| `DNMAX` | client MiB | NVIDIA MiB | outcome |
|---|---|---|---|
| 3 (upstream) | 3282.7 | 7677.3 | loads; 28 layers is 2 under the 30-layer ceiling |
| **6 (shipped)** | 3314.2 | **8013.3** | loads; **179 MiB of 8192 left**, so 28 *is* the ceiling |
| 14 | — | — | **✗ fails to load** — `allocating 837.25 MiB on device 0: cudaMalloc failed` |

* **`-n-max 14` is a 32k option only.** It was measured at `-c 32768 -ngl 32`,
  where the compute buffer is smaller; at 128k it cannot allocate the pp compute
  buffer at all. The +29-45 % figure stands, but not at the shipped context.
* **At `DNMAX=6` the shipped 28 layers is the last startable rung, not two under
  it** — the chain consumed the reserve the formula was built to keep. That is
  why the safe baseline falls from ~1570 to ~1540 MiB even though the display
  client only grows by 31 MiB: the 1070 is the device that sets every ceiling
  here, and the chain ate 336 MiB of it.
* **What the reserve costs, measured** (`results/ngl_reserve_*.jsonl`, 128k,
  5189-token prompt, 64 tokens out, 2 reps each): `-ngl 26` measured pp 33.63 /
  tg 6.413 at `bg_cpu_pct` 1.4, `-ngl 28` measured pp 34.06 / tg 6.663 at 31.1.
  The two 26-layer reps bracket the background correction — 40.8 % background
  costs 4.3 % of generation — so 28 layers is worth roughly **+5 % prefill and
  +7 % generation**.
* **`-ngl 28` is a coin flip against the watchdog.** Two runs of the *same*
  command at the *same* baseline — 1457.4 and 1453.9 MiB, 3.5 MiB apart — peaked
  at **5053.3 MiB (`vram_violation`, killed at 0 s of generation)** and 4850.9.
  `-ngl 26` peaked 4529.1 and 4721.1: 280-470 MiB clear. And the shipped config
  is `-np 2`, which stacks a second slot's buffers on top of these `-np 1` arms,
  so its real margin is worse than the table above.
* **Hence 26 ships and 28 is opt-in** (`NGL=28 ./serve.sh`, on a light desktop).
  Verified at the new default: health 13 s, a completion returns, `exit_code 0`,
  `vram_violation: false`, peak **4428.5** of 5000, client 2971.5, NVIDIA 7689.3
  of 8192 — against 206 / 179 MiB of margin for the 28-layer version of the same
  config.

## Correctness smoke (CPU, `-ngl 0`)

```
build/bin/llama-completion -m models/Qwen3.8-27B-UD-Q4_K_M.gguf -ngl 0 -no-cnv \
    -t 8 -c 512 --seed 42 -p "The capital of France is" -n 24
```
→ `The capital of France is Paris. The capital of Germany is Berlin. The
capital of the United States is Washington, D.C. The capital of`
(`exit_code 0`, 42.0 s wall, RSS peak 15.8 GiB, no cap violation).

## Model load mode **[clean]**

`results/cl_load.jsonl`, `-ngl 10 -d 0`, baseline 788.7 MiB.

| `-lm` | pp t/s | gen t/s | RSS peak MiB | client MiB |
|---|---|---|---|---|
| `auto` (default) | 67.06 | 1.99 | 12 861 | 3540.8 |
| `mmap` | 66.32 | 1.97 | 14 391 | 3540.8 |
| `none` | 74.35 | 1.97 | **296** | 3540.9 |
| `mlock` | — | — | 254 | ✗ abort, exit −6 |
| **`dio`** | **74.55** | 1.97 | **339** | 3540.9 |

Conclusions:

* **`-lm dio` is the fastest mode, `-lm none` a close second; both beat the
  default by ~12 % on prompt throughput.**
* **The "~40x lighter" reading in the RSS column is an artefact and the
  conclusion drawn from it was wrong.** RSS cannot see where the CPU-side
  weights go: `dio` and `none` read them into the Vulkan *host* buffer type,
  which is GTT — system RAM the GPU can address — while `mmap`/`auto` leave them
  as a file-backed mapping. GTT is unreclaimable and unswappable (swap is 0);
  a file mapping is neither. Re-measured at 128k, Q4_K_M, `--fit`, full flag
  set, two interleaved reps each, 5189-token prompt:

  | `-lm` | prompt t/s | gen t/s | peak GTT | `MemAvailable` drop |
  |---|---|---|---|---|
  | `dio` | 46.10 / 46.12 | 1.11 / 1.08 | 16.8 GB | 22.7 / 22.9 GB |
  | `mmap` | 36.15 / 36.38 | 1.22 / 1.17 | 0.44 GB | 7.0 / 6.6 GB |

  So `dio` costs ~16 GB of RAM for ~21 % prompt throughput, and the earlier
  "commits nothing" claim was the opposite of the truth. `serve.sh` ships
  `mmap`; `LM=dio` restores the throughput when RAM is free.
* Generation is unaffected by load mode (1.97–1.99 across all four at depth 0;
  1.08–1.22 at 128k, where `mmap` is marginally ahead).
* **`-lm mlock` is unavailable and unnecessary.** `RLIMIT_MEMLOCK` is 8 MiB soft
  and hard; llama.cpp aborts rather than run unlocked. Raising it needs a
  privileged change and buys nothing — `mlock` pins a *mapping* so its pages
  cannot be reclaimed, but `mmap` already gives a reclaimable mapping and swap
  is 0 so there is nothing to swap to.

## `-ngl` **[clean]**

`results/dio9_ngl.jsonl`, two samples each, `-lm dio`, `-d 0 -p 512 -n 128 -r 1`,
baselines 785–789 MiB, `bg_cpu_pct` 1.1–1.7 %.

| `-ngl` | pp t/s (A / B) | gen t/s (A / B) | client MiB |
|---|---|---|---|
| 8 | 73.35 / 74.00 | 1.927 / 1.942 | 3039.4 |
| **10** | 73.67 / **74.41** | **1.996** / **2.008** | 3540.9 |

Conclusions:

* **`-ngl 10` beats 8 on both axes, 2 of 2** — ~1 % prompt, ~3.5 % generation.
  Take the largest `-ngl` the live baseline allows.
* **Offload does not saturate.** The low rungs, from the loaded ladder
  (`results/clean_ngl.jsonl`, `bg_cpu_pct` 24–51 %): `-ngl 0` 28.10 pp / 0.325
  gen, `-ngl 2` 41.19 / 1.313. `-ngl 0` is **not** a zero-VRAM configuration on
  Vulkan — 1522.1 MiB of client VRAM before a single layer is offloaded.
* The loaded ladder showed a non-monotonic prompt curve (peak at 4–6, *falling*
  at 8–10) that vanishes on an idle host. That curve was the artefact that
  motivated building the idle gate.

## Thread count **[clean]**

`results/cl_threads.jsonl`, `-ngl 10 -d 0 -p 512 -n 128 -r 1 -lm dio`,
baseline 792.8 MiB.

| `-t` | pp t/s | gen t/s |
|---|---|---|
| 4 | 74.44 | 2.03 |
| 6 | 74.25 | **2.10** |
| **8** | 74.18 | 1.98 |
| 12 | **74.44** | 1.99 |
| 16 | 68.32 | 1.86 |

Conclusions:

* **`-t 4` through `-t 12` are equivalent** (74.18–74.44 pp, 1.98–2.10 gen) with
  no consistent ordering. Keep the default `-t 8`.
* **`-t 16` is mildly worse** (−8 % prompt, −6 % generation). Do not raise the
  thread count above the physical core count.
* The earlier "`-t 12` halves generation / `-t 16` collapses to 0.14 t/s" was
  load, not configuration.

## KV cache dtype **[clean]**

`results/dio9_kv.jsonl` at depth 8192 and `results/cl_kv0.jsonl` at depth 0, both
`-ngl 10 -p 512 -n 128 -r 1 -lm dio`, baselines 785.5 / 794.8 MiB.

Depth 0 — **all five are equivalent** (spread ~3 %, within noise):

| ctk/ctv | pp t/s | gen t/s | client MiB |
|---|---|---|---|
| f16/f16 | 72.21 | 1.802 | 3540.9 |
| q8_0/f16 | 71.20 | 1.802 | 3540.2 |
| q8_0/q8_0 | 72.40 | 1.796 | 3541.2 |
| q4_0/q4_0 | 72.50 | 1.800 | 3538.2 |
| bf16/bf16 | 73.36 | 1.848 | 3540.9 |

Depth 8192 — **quantizing now pays**:

| ctk/ctv | pp t/s | gen t/s | client MiB |
|---|---|---|---|
| f16/f16 | 66.35 | 1.579 | 3605.3 |
| q8_0/f16 | 64.24 | 1.699 | 3589.4 |
| **q8_0/q8_0** | **66.72** | 1.685 | 3607.4 |
| **q4_0/q4_0** | 61.56 | **1.730** | 3556.4 |
| bf16/bf16 | 65.75 | 1.632 | 3605.3 |

Conclusions:

* **KV dtype is free at shallow context and worth ~9 % generation at depth.** At
  depth 0 the five dtypes are indistinguishable; at depth 8192 `q4_0/q4_0`
  generates 1.730 against f16's 1.579 (**+9.6 %**) for 7 % less prompt, and
  `q8_0/q8_0` is the balanced choice (best prompt, 1.685 gen).
* **For a generation-bound workload, use `q4_0/q4_0` with `-fa on`** — it costs
  nothing shallow and wins deep.
* **KV dtype barely moves VRAM** (±50 MiB across all ten arms). Only 16 of the 64
  layers carry a KV cache — the rest are Gated DeltaNet linear-attention layers —
  and only layers 3 and 7 fall inside `-ngl 10`.
* `-fa on` is **mandatory** with a quantized V cache; `-fa off` aborts at
  context creation with `quantized V cache requires flash_attn to be enabled`
  (exit 1, ~4 s, no rows).

## Flash attention at depth 8192 **[clean]**

`results/cl_fa.jsonl`, pinned to `q4_0/q4_0`, `-ngl 10 -d 8192 -lm dio`:
`-fa on` → 61.79 pp / 1.77 gen, client 3556.4, 214 s.
`-fa off` → exit 1 at 4 s (above), a flag-validation abort, not a crash.

## Generation cost vs context depth **[clean]**

`results/cl_depth.jsonl`, `-ngl 10 -r 1 -lm dio`, baseline 785.5 MiB.

| depth | pp t/s (p512) | pp t/s (p128) | gen t/s | client MiB |
|---|---|---|---|---|
| 0 | **74.46** | 47.65 | **2.00** | 3540.9 |
| 2048 | 71.76 | 45.24 | 1.92 | 3557.3 |
| 4096 | 69.97 | 44.07 | 1.83 | 3573.3 |
| 8192 | 66.29 | 42.07 | 1.53 | 3605.3 |
| 16384 | 59.17 | 38.18 | 1.20 | 3669.3 |
| 32768 | 50.70 | 33.49 | 0.85 | 3797.4 |

Conclusions:

* **Depth degrades throughput gracefully and monotonically** — generation
  2.00 → 1.53 at 8k (−24 %) → 1.20 at 16k (−40 %) → 0.85 at 32k (−58 %); prompt
  −32 % at 32k. There is no cliff.
* **`-d 32768` fits at `-ngl 10` with `-lm dio`** (peak 4639.2 MiB at a 785.5 MiB
  baseline, client 3797.4). Earlier drafts had it breaching, under a heavier
  desktop and the mmap load mode.
* **The KV cache is not the VRAM problem at depth.** Client VRAM grows only
  3540.9 → 3797.4 MiB from depth 0 → 32768 (+257 MiB) because only 16 layers
  have a KV cache.
* `-d/--n-depth` is the only context-size knob in `llama-bench`; `-o json` does
  not echo `n_ctx`, so read `n_depth` from the rows.

## KV offload and op offload **[clean]**

`results/dio8_nkvo.jsonl`, `results/dio8_nopo.jsonl`, `-ngl 8 -d 0 -lm dio`,
`bg_cpu_pct` 0.8–8.6 %.

| flag | pp t/s | gen t/s |
|---|---|---|
| `-nkvo 0` (default) | 74.12 | 1.773 |
| `-nkvo 1` | 74.02 | 1.748 |
| `-nopo 0` (default) | 74.02 | 1.879 |
| `-nopo 1` | **12.22** | 1.930 |

* **`-nkvo` makes no measurable difference** — keep the default. An earlier
  claim that `-nkvo 1` cost 28 % generation was load.
* **`-nopo 1` is catastrophic** — 12.22 t/s prompt, an 84 % collapse. Never use
  it.

## Batch size at depth 4096 **[clean]**

`results/dio9_batch.jsonl`, `-ngl 10 -d 4096 -lm dio`, baseline 785.5 MiB.

| `-b`/`-ub` | pp t/s | gen t/s | client MiB |
|---|---|---|---|
| **2048/512 (default)** | **70.26** | 1.819 | 3573.3 |
| 1024/256 | 59.09 | 1.816 | 3310.7 |
| 512/128 | 45.06 | 1.808 | 3180.6 |
| 256/64 | 29.48 | 1.837 | 3168.4 |

Conclusions:

* **The llama-server default is the fastest.** Prompt throughput falls
  monotonically with the micro-batch (70.26 → 29.48) while generation is flat
  ~1.82. Smaller micro-batches buy VRAM (3573 → 3168 MiB client) and nothing
  else — lower them only if the cap is tight.
* An earlier draft had 1024/256 winning; that was the default arm running at
  55.5 % background load against 33.8 % for its rival.

## Context-shape reference **[clean]**

`results/cl_ctx.jsonl`, `-ngl 10 -lm dio`, baseline 785.5 MiB.

| shape | pp t/s | gen t/s |
|---|---|---|
| pp512 / tg128 | 74.49 | 1.98 |
| pp2048 / tg128 | 73.27 | 1.95 |
| pp128 / tg512 | 47.55 | 1.95 |
| tg128 only | — | 1.99 |
| pp512 only | 74.53 | — |

Prompt throughput is flat in prompt *length* (74.49 at 512 vs 73.27 at 2048) and
generation is flat in generation *length*. What costs is accumulated context
depth — see the depth ladder above.

## Quant comparison **[clean]**

A smaller quant has smaller layers, so it can offload more before hitting the
cap — and this workload wants offload. Measured with `scripts/quant_compare.sh`,
all `-lm dio`, baselines ~800–850 MiB.

### Offload ceiling

Client VRAM per layer, from a `-ngl` ladder per quant
(`results/qc_ladder.jsonl`, `results/qc_hi.jsonl`):

| quant | file size | MiB per layer | max `-ngl` | client at max |
|---|---|---|---|---|
| UD-Q4_K_M | 16.46 GB | 243 | 12 | 4015.1 |
| UD-Q3_K_XL | 13.15 GB | 194 | 16 | 4114.6 |
| UD-IQ3_S | 12.04 GB | 182 | 16 | 3968.3 |
| UD-Q2_K_XL | 9.83 GB | **155** | **20** | 3929.3 |

### Throughput at each quant's own ceiling

`-d 0 -p 512 -n 128 -r 1 -lm dio`:

| quant | `-ngl` | pp t/s | gen t/s |
|---|---|---|---|
| UD-Q4_K_M | 12 | 74.73 | 1.88 |
| UD-Q3_K_XL | 16 | 77.93 | 2.14 |
| UD-IQ3_S | 16 | 78.16 | 2.18 |
| **UD-Q2_K_XL** | **20** | **80.79** | **2.86** |

For Q2_K_XL the three rungs give 80.62 / 2.65, 80.97 / 2.75 and 80.79 / **2.86**
at `-ngl` 16 / 18 / 20 — generation rises monotonically with offload. **A smaller
quant is worth +52 % generation**, which is not a marginal lever.

### Quality — and why the first corpus was not good enough

| quant | PPL on `data/ppl_corpus.txt` (184 k tokens) | Δ | PPL on `data/eval_corpus.txt` (3 k tokens) | Δ |
|---|---|---|---|---|
| UD-Q4_K_M | **3.9057** | — | 4.0136 | — |
| UD-Q3_K_XL | 4.4392 | **+13.7 %** | 4.1417 | +3.2 % |
| UD-IQ3_S | 4.8361 | **+23.8 %** | 4.1614 | +3.7 % |
| UD-Q2_K_XL | 6.2984 | **+61.3 %** | 4.3511 | +8.4 % |

`logs/ppl-*.log` (6 chunks) and `logs/pplbig-*.log` (40 chunks).

Conclusions:

* **UD-Q4_K_M is the right choice, but not for the reason first assumed.** The
  speed gain from a smaller quant is large (+52 % generation), not marginal — the
  quality cost is simply larger still. Q2_K_XL buys 52 % speed for **+61 %
  perplexity**.
* **`data/eval_corpus.txt` is the llama.cpp README**, and perplexity over 6
  chunks of it understated every gap by 3–7×: Q2_K_XL read as +8.4 % there and
  +61.3 % on 184 k tokens of prose. A ±3 % standard error cannot resolve a
  +3.2 % gap, and a narrow technical domain flatters every quant. Use the larger
  corpus — `data/ppl_corpus.txt` is Project Gutenberg 1342, sha256 `81300b79…`.
* **Perplexity is load-insensitive**, making these the most trustworthy numbers
  in this file: they were taken while other stages' throughput was still being
  depressed by host load.
* The intermediate quants are not compelling either: Q3_K_XL +13.7 % PPL for
  +14 % generation; IQ3_S +23.8 % for +16 %.

## MTP (multi-token prediction) speculation **[clean]**

`results/final_mtp.jsonl`, `-ngl 8 -c 8192 -t 8 -np 1`, 5189-token prompt,
`--n-predict 64`, `--server-extra "-lm dio -b 2048 -ub 512"`, interleaved
`--reps 2` so arm order cannot confound, baseline 788.7 MiB.

| arm | pp t/s | **gen t/s** | `draft_n` / accepted | client MiB | load s |
|---|---|---|---|---|---|
| `base` r0 | 67.61 | 1.7189 | — | 2793.9 | 6.0 |
| **`mtp-sidecar`** r0 | 62.42 | **3.3989** | 48 / 47 | 3291.6 | 7.0 |
| `base` r1 | 68.53 | 1.7189 | — | 2793.9 | 6.0 |
| **`mtp-sidecar`** r1 | 63.10 | **3.4018** | 48 / 47 | 3291.2 | 7.0 |

Conclusions:

* **MTP nearly doubles generation: 1.7189 → 3.4004 t/s, +97.8 %**, winning
  **2 of 2** interleaved pairs. `base` measured *bit-identical* (1.7189) across
  both reps, so this is the most trustworthy number in the file.
* **Cost: ~8 % prompt throughput, +498 MiB client VRAM, ~17 % longer load.**
  Worth it for generation-dominated workloads; not for long prompts.
* **`--spec-type draft-mtp -md models/mtp-Qwen3.8-27B-Q4_0.gguf -ngld 0` is the
  configuration to use.** `-md` is *not* mandatory on qwen35 — `mtp-nomd`
  (`--spec-type draft-mtp` alone) also drafts, because UD-Q4_K_M already carries
  the four `blk.64.nextn.*` tensors — but the sidecar is the higher-precision
  replacement. `base`'s loader log lists all four as `unused tensor … ignoring`;
  the speculative arms do not.
* **`--ngld 0` is required.** The default `-1` (auto) offloads the 1.37 GB draft
  file to VRAM and breaches the cap. With `-ngld 0` the draft head runs on the
  CPU — fine at `-ngl 8`, and the reason the sidecar will **not** fit at
  `-ngl 10`: client 3787–3809 MiB, breached twice in `results/clean_mtp.jsonl`.
* **The default `--spec-draft-n-max` (3) is optimal.** Drafting further ahead
  costs more than it gains — acceptance falls and the draft head does more work:

  | `--spec-draft-n-max` | gen t/s | draft / accepted | acceptance |
  |---|---|---|---|
  | **3 (default)** | **3.4004** | 48 / 47 | 98 % |
  | 5 | 3.283 | 53 / 52 | 98 % |
  | 8 | 3.242 | 59 / 55 | 93 % |

  (`results/mtp_nmax.jsonl`; the `n-max 5` pair was unstable at 3.051/3.515, the
  others reproduced to <1 %.) Leave the flag alone.
* **MTP's benefit is configuration-dependent — it is not additive with a smaller
  quant.** The same interleaved A/B run against `UD-Q2_K_XL` at `-ngl 16` gives
  only **+3.6 %**, not ~2x:

  | trunk | `-ngl` | base gen t/s | sidecar gen t/s | delta |
  |---|---|---|---|---|
  | UD-Q4_K_M | 8 | 1.7189 | **3.4004** | **+97.8 %** |
  | UD-Q2_K_XL | 16 | 1.867 | 1.935 | +3.6 % |

  (`results/mtp_q2.jsonl`.) Speculation still works — 47/48 accepted — so this is
  not an acceptance failure. With `-ngld 0` the draft head runs on the CPU: at
  `-ngl 8` the target is so CPU-bound that drafting ahead pays, whereas at
  `-ngl 16` the target is fast enough that the CPU draft becomes the bottleneck
  and there is nothing left to win. **MTP is a `-ngl 8` / Q4_K_M win.**
* **The fastest generation configuration measured is therefore Q4_K_M + sidecar
  at `-ngl 8` (3.4004 t/s)** — ahead of Q2_K_XL at `-ngl 16` with or without MTP
  (1.867 / 1.935 t/s) at the same prompt shape.
* **History worth keeping:** across three earlier designs the figure came out as
  +56 %, −12 % and +120 %. Only the idle interleaved A/B is trustworthy.

### The draft chain: `--spec-draft-n-max` and `--spec-draft-p-min` **[clean]**

llama.cpp's MTP defaults are `--spec-draft-n-max 3` and `--spec-draft-p-min
0.00` — the chain stops on *length*, never on confidence — and neither had been
swept on this host. Measured at `-ngl 32 -c 32768 -ts 6,1 -np 1` (a real
`serve.sh` rung, 4 layers under the measured 36-layer 32k ceiling; chosen over
the shipped 128k/28 because the desktop was holding ~1.6 GiB of the Vega and
would have left the shipped config ~16 MiB of cap margin), `-lm dio -b 2048 -ub
512 -ctk q4_0 -ctv q4_0 -fa on`, `--n-predict 64`, interleaved reps,
`results/draft_chain_*.jsonl` + `results/draft_chain2_*.jsonl`. Every row is
`gen t/s (bg_cpu_pct)`; `bg_cpu_pct` is quoted because it is what decides
whether two arms are comparable:

| arm | feature-list continuation (46/48 accepted) | mid-document (32/90 = 26 %) |
|---|---|---|
| `-n-max 3` (upstream default) | 5.98 (7.6) / 5.33 (9.5) | 3.41 (8.8) / 3.67 (3.9) |
| `-n-max 6` | 7.05 (1.4) | 2.64 (1.5) |
| `-n-max 6 -p-min 0.5` | 7.08 (2.8) / 7.21 (6.7) | 3.63 (1.4) |
| `-n-max 10 -p-min 0.5` | 6.07 (19.6) / 7.17 (12.9) | 2.95 (13.2) / 3.08 (9.3) |
| `-n-max 14 -p-min 0.5` | **7.71 (24.7) / 7.76 (9.2)** | not measured |

* **`-n-max 6 -p-min 0.5` is a strict win over the default: +18 % where drafts
  land, no loss where they do not.** It is what `serve.sh` now ships.
* **Chain length is the lever; `-p-min` is not an acceptance proxy.** On the
  26 %-acceptance prompt `-n-max 6` alone costs **−25 %** (2.64 vs 3.41/3.67) —
  the chain keeps drafting tokens the target then rejects, and on a pipelined
  split every rejected position is still a full pass. `-p-min 0.5` removes that
  loss (3.63) but cannot remove it *further*: at `-n-max 10` the same prompt
  still drafted 110 tokens for 38 accepted (35 %), so the top draft token's
  probability stayed above 0.5 throughout. **Confidence gating and acceptance
  are different things on this model**, which is why the chain length has to be
  chosen for the content and `-p-min` is only a safety net.
* **Where acceptance is high the chain wants to be long, and the default leaves
  a lot on the table.** `-n-max 14` measures **+29-45 %** over `-n-max 3`
  (7.71/7.76 against 5.98/5.33), reproducibly (0.6 % spread across reps, and the
  *higher*-background rep is the faster one). The marginal economics say why:
  one extra draft step costs ~76 ms for ~0.96 accepted tokens — a marginal
  ~12.6 t/s against the 7.1 t/s the arm already runs at, i.e. still worth buying
  at 14. It is not the shipped default because it costs **−13 %** on the
  low-acceptance prompt (2.95/3.08 against 3.63), and a coding agent's turns
  vary in acceptance turn to turn.
* **None of this changes the output.** Greedy drafting plus target verification
  is exactly target-greedy decoding; `-n-max`/`-p-min` only decide how much work
  is spent trying. The measured `draft_n_accepted / draft_n` stays 96-100 % on
  the high-acceptance prompt across every arm.
* **Cost is negligible:** client VRAM 3026.4 MiB at `-n-max 3` against 3035.8 at
  6 and 3077.4 at 14 (+51 MiB, ~2 layers' worth of nothing — the extra output
  rows, not weights).

### `ngram-simple` is a loss even on verbatim output **[clean]**

`RESULTS.md`'s earlier verdict on n-gram speculation — "the ngram path found no
usable match on this prompt" — was measured on *prose*, which is the one content
an n-gram drafter cannot help with. Retested on the case it exists for: a
18292-char prompt containing all of `scripts/bench.py` with "return the complete
file verbatim", whose output *is* the file (`.content` begins
`#!/usr/bin/env python3`), `--n-predict 96`, `results/ngram_code_*.jsonl`:

| arm | pp t/s | gen t/s | drafts accepted/generated | `bg_cpu_pct` |
|---|---|---|---|---|
| MTP (`-n-max 3`) | 40.36 / 40.38 | **6.769 / 6.848** | 71/71 | 1.4 / 0.6 |
| MTP + `ngram-simple` | 40.37 / 40.43 | 5.308 / 5.311 | 91/91 | 0.8 / 0.6 |
| `ngram-simple` alone | 43.00 / 42.93 | 5.054 / 5.053 | 86/86 | 0.6 / 0.5 |

* **Slower, at 100 % acceptance, with 0.5 % reproducibility.** So the earlier
  "adds nothing" was not a content artefact — chaining `ngram-simple` onto
  `draft-mtp` is a **22 % loss** and n-gram speculation on its own is a **26 %
  loss** against MTP alone, on the most favourable content that exists for it.
* **The reason is the shape of the drafts, not their accuracy.** n-gram drafted
  86 tokens over 96 emitted in 10 target steps (8.6 accepted per step) where MTP
  drafted 71 in 25 steps (2.8 per step): n-gram buys *long* steps and pays for
  them — 1.9 s per step against 0.56 s. On a split whose CPU stage owns 33 of 65
  layers, every verified position costs real time, so the extra ~5 accepted
  tokens per step do not cover a 3.4× step cost. MTP's short, high-confidence
  chains are the right shape for this host; long ones are not.
* Not a tuning problem in the way the split-mode gap is, but note it *is* the
  `--spec-ngram-simple-size-m` (default 48) that sets the step length — a much
  shorter `size_m` was not tried.

## Thunderbolt eGPU: one model across two GPUs **[clean]**

An NVIDIA GTX 1070 (GP104, 8 GB) in a Thunderbolt 3 enclosure was added, giving a
second, independent VRAM pool. Setup (driver, the 288 MB BAR1 window fix, the
CUDA build) is in the README. Both backends live in one binary:

```
CUDA0:   NVIDIA GeForce GTX 1070   (8106 MiB, 8022 MiB free)
Vulkan0: AMD Radeon Graphics (RADV VEGA10) (8176 MiB, 6933 MiB free)
```

One model instance spreads across both, with the remainder on CPU, via
`-dev CUDA0,Vulkan0 -sm layer -ts 4,1 -ngl N`.

### Measured at a realistic shape

5188-token prompt, `-c 8192`, `-n 32`, `-lm dio`, `-ctk q4_0 -ctv q4_0 -fa on`:

| config | layers offloaded | sys peak MiB | NVIDIA peak MiB | prompt t/s | gen t/s |
|---|---|---|---|---|---|
| Vega 10 only, `-ngl 8` | 8 | 4349 | 87 | **66.66** | 1.640 |
| Vega 10 only, `-ngl 10` | 10 | 4846 | 87 | **66.96** | 1.740 |
| 1070 only, `-ngl 24` | 24 | 1237 | 6967 | 36.74 | 2.160 |
| 1070 only, `-ngl 28` | 28 | 1228 | 7873 | 39.63 | 2.540 |
| 1070 only, `-ngl 30` | 30 | 1220 | 7445 | **✗ fail** | **✗ fail** |
| **split `-ts 4,1 -ngl 40`** | **40** | 4304 | 7633 | 50.60 | **3.240** |

Conclusions:

* **The split dominates on generation and is second on prompt.** 40 layers
  offloaded against 28 for the 1070 alone and 10 for the Vega 10; +28 %
  generation over the best 1070-only config.
* **The 1070-only configuration fails at this shape.** `-ngl 30` cannot allocate
  the compute buffer for a 5188-token batch alongside 30 layers of weights in
  8 GB. Splitting moves weights to a second device and frees the room — so the
  split is not just faster, it is the configuration that works.
* **The Vega 10 is the better prefill engine, the 1070 the better offloader.**
  Vega-only prompts at 66.7 t/s against the 1070's 39.6, because the Vega 48 has
  ~2× the FP32 throughput (3840 vs 1920 shaders) and prefill is compute-bound;
  the 1070 wins generation purely by holding more layers.
* The Thunderbolt link trains at **2.5 GT/s ×4** (PCIe 1.0, ~1 GB/s) where
  8.0 GT/s is available — and it does **not** matter: only ~20 KB crosses the
  CPU↔GPU boundary per token.

### Context length trades against layer count

At 128k the KV cache competes with the weights for the same VRAM. Only 16 of the
64 layers are full-attention, and with `q4_0` KV they cost ~18 KiB/token across
all 16, i.e. ~37 MiB per offloaded layer at 131 072 tokens:

| `-ts` | `-ngl` | `-c` | exit | sys peak MiB | NVIDIA peak MiB |
|---|---|---|---|---|---|
| 4,1 | 40 | 131072 | 1 | — | ✗ needs 1152 MiB KV with 7067 MiB of weights |
| 4,1 | 32 | 131072 | **0** | 3893 | 7839 |
| 4,1 | 36 | 131072 | 1 | 3765 | 6453 |
| 3,1 | 32 | 131072 | **0** | 4518 | 7213 |

So **128k costs ~8 layers of offload** (40 → 32). f16 KV is not an option here:
~8.6 GB across the 16 full-attention layers, more than either GPU has free.
`-ctk q4_0 -ctv q4_0 -fa on` is mandatory at this context.

### 128k measured end to end

A genuine 130 729-token prompt, `-dev CUDA0,Vulkan0 -sm layer -ts 4,1 -ngl 32
-ctk q4_0 -ctv q4_0 -fa on -c 131072`, on an idle host (`bg_cpu_pct` 2.9 %):

| | |
|---|---|
| exit | 0 |
| wall | 4413 s |
| prompt eval | 130 729 tokens in 4388 s = **29.79 t/s** |
| generation | 838.13 ms/token = **1.19 t/s** |
| system peak | 4314 MiB (cap 5000) |
| NVIDIA peak | 7945 of 8192 MiB |
| RSS peak | 9629 MiB |

So 128k is **usable**: 1.19 t/s generation, 29.8 t/s prompt, at the cost of a
73-minute prefill. Generation at this depth beats what the single-GPU depth ladder
would predict — extrapolating `-ngl 10` at 32k (0.85 t/s) suggested 0.3-0.4 t/s,
but offloading 32 layers across two GPUs more than compensates for the context.
The 1070 finishes at 7945 of 8192 MiB, so `-ngl 32` is at the edge; `-ngl 36`
does not fit.

### MTP at the split **[clean]**

128k context, `data/long_prompt.txt` (5246-token prompt), one `/completion` of 64
tokens, `-lm dio -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on -np 1`, idle host
(`bg_cpu_pct` 1.4–1.8 %). `results/opt_ab_long.json`,
`results/opt_ab_confirm.json`, `results/opt_ngld.json`. The last four rows are
two interleaved reps each; spread < 1 %.

| arm | `-ts` | `-ngl` | prompt t/s | generation t/s | client MiB | NVIDIA peak MiB |
|---|---|---|---|---|---|---|
| base | 4,1 | 28 | 39.21 | 2.681 | 2174 | 7127 |
| MTP, draft on CPU (`-ngld 0`) | 4,1 | 26 | 34.85 | 4.509 | 2528 | 7459 |
| MTP, draft on CPU | 4,1 | 28 | 36.17 | 4.640 | 2528 | 8049 |
| MTP, draft on the Vega (`-ngld 1`) | 6,1 | 26 | 35.37 | 5.42 | 2835 | 7217 |
| MTP, draft on the Vega (`-ngld 1`) | 6,1 | 28 | 36.79 | 5.67 | 3151 | 7541 |
| MTP, draft on the Vega (`-ngld 1`) | 8,1 | 28 | 36.72 | 5.63 | 2835 | 7803 |
| **MTP, draft on the Vega (`-ngld 99`)** | **6,1** | **28** | **36.90** | **6.22** | **3384** | 7541 |

Conclusions:

* **The draft head belongs on the Vega 10, not the CPU** — that is the change
  `serve.sh` now ships. At the same `-ngl 28`, moving the draft from CPU to
  `-devd Vulkan0` is 4.640 → 6.22 t/s (**+34 %**); against the previous default
  (CPU draft, `-ngl 26`) it is 4.509 → 6.22 (**+38 %**), for +6 % prompt and
  ~856 MiB more of the display GPU (client 2528 → 3384). The MTP block's
  forward pass is *serial* with the target's, so once 26+ trunk layers are
  offloaded the CPU draft is the bottleneck; the 1070 has no room for the draft
  and the Vega does.
* **`-ngld 99`, not `-ngld 1`.** The draft declares
  `qwen35.nextn_predict_layers = 1`, and offloading exactly that layer still
  leaves the draft's output projection (151k × 5120, a matmul per draft step) on
  the CPU. A count above the layer count moves the non-repeating tensors too:
  measured **+10 %** generation (5.66 → 6.22 t/s) for +234 MiB of the Vega
  (client 3151 → 3384), 2 of 2 interleaved pairs.
* **`-ts 6,1`, not 4,1.** The draft costs ~1.5 GB of the display GPU, so the
  trunk's share there must shrink: `-ts 4,1` puts the draft's weights on top of
  ~6 trunk layers and reaches client 3644 MiB, breaching the cap under a normal
  desktop baseline. 6,1 measures 3384. `-ts 8,1` is a viable fallback when the
  desktop is heavy — at `-ngld 1` it measured 5.63 t/s against 5.67 and client
  2835 against 3151, i.e. ~1 % of generation for 316 MiB of headroom.
* **`-ctkd q4_0 -ctvd q4_0` is not optional at 128k.** The draft's own KV is f16
  by default: 4 kv heads × 256 × 2 × 2 B = 4 KiB/token, ~537 MiB at 131072
  tokens, against ~134 MiB at q4_0. Measured on the Vega draft at 128k, the
  quantized draft cache is worth 367 MiB of client VRAM.
* **MTP costs the 1070 enough that the un-speculated layer count no longer
  fits.** At 128k, `-ngl 32` with MTP aborts before load:
  `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 901.25 MiB on device
  0: cudaMalloc failed: out of memory` → `failed to allocate compute pp
  buffers`; the CPU-draft variant fails identically. At 8k, `-ngl 40` exits 1
  before health while 38 starts and completes clean. See "Layer ceiling with the
  draft on the Vega" for the rungs `serve.sh` derives from.
* **Superseded:** the earlier version of this section reported +29 % (2.73 →
  3.52 t/s) for the CPU draft at `-ngl 26` and concluded `-ngld 0` was the
  configuration to use. Both are now wrong — see the content-dependence finding
  below for why that particular 3.52 was low, and the draft-on-Vega row for why
  `-ngld 0` is not the fastest. The old `-ngld 0` claim that "the 1070 has no
  room for it" was true and remains the reason the draft goes to the *Vega*.

#### Layer ceiling with the draft on the Vega **[clean]**

`scripts/split_fit.py` at the shipped flags (`-dev CUDA0,Vulkan0 -sm layer -ts
6,1 -np 1`, `-devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0 -lm dio -b 2048 -ub
512 -fa on`), which loads the server and then issues one real completion —
`results/split_fit.jsonl`, `results/split_fit_long.jsonl`:

| context | `-ngl` | NVIDIA peak MiB | client MiB | prompt t/s | generation t/s | verdict |
|---|---|---|---|---|---|---|
| 8192 | 36 | 7503 | 3188 | 21.15 | 5.39 | fits |
| 8192 | **38** | 7927 | 3188 | 22.38 | 5.30 | **last startable** |
| 8192 | 40 | 7883 | 2093 | — | — | exit 1, no health |
| 32768 | 34 | 7639 | 3025 | 20.12 | 5.07 | fits |
| 32768 | **36** | 7849 | 3290 | 21.14 | 5.38 | **last tested** |
| 131072 | 28 | 7525 | 3383 | 17.37 | 4.39 | fits |
| 131072 | 30 | 7963 | 3383 | 18.12 | 4.51 | fits |
| 131072 | 32 | 7361 | 1851 | — | — | exit 1, no health |

And the same two 128k rungs with the full 5246-token prompt
(`--prompt-chars 0`, which is what the depth caveat below is about):

| context | `-ngl` | NVIDIA peak MiB | client MiB | prompt t/s | generation t/s |
|---|---|---|---|---|---|
| 131072 | **28** | 7541 | 3384 | 36.95 | **6.18** |
| 131072 | 30 | 7979 | 3384 | 38.54 | 6.42 |

* **The ceiling is the 1070, not the display cap.** At 128k `-ngl 32` does not
  even load: `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 901.25 MiB
  on device 0: cudaMalloc failed: out of memory` → `failed to allocate compute
  pp buffers` (`logs/split_fit-32.log`). At 8k `-ngl 40` exits 1 before health.
  The Vega sits ~1.2 GB under its cap at every point above.
* **`-ngl 30` at 128k is startable and 4 % faster than 28, and `serve.sh` still
  ships 28.** These probes peak at depth 5246; the flash-attention workspace
  grows with context, and the 1070 aborts somewhere around 8100–8189 MiB — it
  did at `-ngl 30 -ts 4,1` with the CPU draft, and at `-np 4` even for
  `-ngl 28` (SIGABRT, 8189 of 8192). 28 leaves ~650 MiB of the 1070 free to
  reach 131072 tokens; 30 leaves 213.
* **Client VRAM is not monotonic in `-ngl`** (8192/36 and 8192/38 both 3188;
  32768/32 and 34 both 3025) because `-ts` rounding decides how many whole
  layers the Vega takes and extra layers land on CUDA0. Read the NVIDIA
  counter, not the client one, when tuning up.
* `serve.sh` derives `-ngl` as `32 - (CTX - 32768)/16384`, which is two layers
  under the last startable rung at the 32k and 128k ends, and deliberately
  conservative below 32k. Those rungs (38/36/30) were measured with upstream's
  3-token draft chain; the shipped 6-token chain moves the 128k ceiling to 28,
  which is why the formula's constant is 32 rather than 34 — see "The draft
  chain spends the 1070's reserve".

#### Threads at the split **[clean]**

`-t` matters more here than on the single-GPU path, where 4–12 measured
equivalent. Shipped config (`-ngl 28 -ts 6,1 -np 1`, 128k context, 4500-character
mid-document prompt, 64 tokens out), `results/opt_threads_split.json`:

| `-t` | prompt t/s | generation t/s | `bg_cpu_pct` |
|---|---|---|---|
| **8** | 34.06 | **3.01** | 1.8 |
| 12 | 34.05 | 2.92 | 3.0 |
| 6 | 34.03 | 2.61 | 2.0 |
| 4 | 33.78 | 2.08 | 2.5 |

* **8 physical cores, not 16.** `-t 12` costs 3 % and `-t 6` costs 13 %; the
  prompt rate is flat across all four. `-t 8` reproduced at 3.008 in the earlier
  content-dependence run (`bg_cpu_pct` 1.7), so the ranking is not a single
  sample.
* One `-t 8` repeat landed at 2.217 t/s with `bg_cpu_pct` 14.1 — the background
  load the method section warns about, not a thread effect. Discarded.
* Fewer CPU-resident trunk layers than the single-GPU path does **not** mean
  fewer threads help: the draft and the target's CPU layers are serial, so the
  CPU work that remains is on the critical path.

The two other thread knobs are batch threads and CPU affinity, and neither helps
(`results/cpu_pin_fit.jsonl`, and the `-tb` table under "Prefill-side levers"
below). Pinning the 8 threads to the 8 physical cores (`--cpu-strict 1 -Cr 0-7`)
is neutral on prompt (36.92 vs 36.95) and −3 % on generation (6.054 vs 6.234);
pinning across the whole 8c/16t package (`-Cr 0-15`) costs **38 %** of
generation (3.867 t/s). llama.cpp does not document how the mask maps threads to
CPUs, so the mechanism is unestablished — but the default, un-pinned placement
is the fastest of the three, so both knobs are best left at their defaults.

#### MTP's benefit is content-dependent **[clean]**

The same configuration on a *different* continuation of the same corpus —
`data/long_prompt.txt` truncated to its first 4500 characters, so generation
starts mid-document instead of at the end — `-ngl 28 -ts 6,1`, two interleaved
reps, `results/opt_midprompt.json`:

| arm | prompt t/s | generation t/s | draft accepted |
|---|---|---|---|
| base | 36.23 | 2.746 | — |
| MTP, draft on the Vega | 34.09 | 2.997 | **27 / 104 (26 %)** |

* **+9 % generation here against +132 % on the feature-list continuation**
  (2.681 → 6.224, 46/48 accepted). Acceptance per draft step is what sets the
  win, and it ranges from 26 % to 98 % across two prompts from the *same*
  document. Quote MTP's benefit with its acceptance rate or not at all.
* The Vega draft helps **most when acceptance is lowest**: on this prompt the
  CPU-draft variant at `-ngl 26 -ts 4,1` measured 1.894 t/s (31/93 accepted)
  where the Vega draft at `-ngl 28 -ts 6,1` gives 2.997 — the draft's own cost
  dominates exactly when few drafts land, so moving it off the CPU is worth the
  most in the worst case.
* MTP never measured as a *loss* at the shipped configuration, but +9 % is the
  honest floor for a generation-bound workload.

#### Speculation variants that change nothing **[clean]**

The same mid-document continuation as the content-dependence row above
(`data/long_prompt.txt` truncated to 4500 chars, `-ngl 28 -ts 6,1 -np 1`,
`--n-predict 64`, `-lm dio -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on`),
`results/spec_ab.jsonl`:

| arm | prompt t/s | generation t/s | draft / accepted |
|---|---|---|---|
| shipped MTP (`--spec-type draft-mtp -md … -devd Vulkan0 -ngld 99`) | 34.11 | 2.855 | 27 / 104 |
| + `--spec-draft-sampling probabilistic` | 34.00 | 2.946 | 27 / 104 |
| + `ngram-simple` (`--spec-type draft-mtp,ngram-simple`) | 33.94 | 2.957 | **27 / 104** |

* **Both variants draft exactly the same 104 tokens and land 27 of them**, so
  the ≤3.6 % spread is single-sample noise, not an effect. Probabilistic draft
  sampling does not move acceptance here, and chaining `ngram-simple` onto
  `draft-mtp` adds nothing — the ngram path found no usable match on this
  prompt. Neither is worth carrying. **Note the prompt:** this is prose, which an
  n-gram drafter cannot help with by construction. Retested on the content it
  exists for — output that is a verbatim copy of the context, 100 % of drafts
  accepted — `ngram-simple` is not merely useless but a **22 % loss** chained
  onto MTP and 26 % alone; see "`ngram-simple` is a loss even on verbatim
  output".
* The run also reproduced the content-dependence figure exactly (27/104, 26 %),
  which is a good check on that section.

### Prefill-side levers that are dead ends **[clean]**

Prompt throughput at depth is the expensive number here (29.79 t/s on a real
130 729-token prefill, ~73 min), so three ways to raise it were tried at the
shipped split (`-ngl 28 -ts 6,1` + MTP on the Vega, 15 907-char / 5246-token
prompt, `--n-predict 32`).

**Batch threads do nothing** — `results/tb8_fit.jsonl`, `tb12_fit.jsonl`,
`tb16_fit.jsonl`:

| `-tb` | prompt t/s | generation t/s |
|---|---|---|
| 8 (= `-t`, default) | 36.95 | 6.234 |
| 12 | 36.96 | 6.264 |
| 16 | 36.24 | 6.139 |

All three within 2 %, i.e. noise. This is the same finding as the thread sweep
seen from the prefill side: the CPU work that remains is on the serial path, so
handing prompt processing more threads than `-t` buys nothing.

**Larger batches are forbidden by the cap** — `results/batch_hi_fit.jsonl`:

| `-b` / `-ub` | result |
|---|---|
| 4096 / 512 | 37.04 prompt / 6.241 gen — identical to the default 2048/512 |
| 2048 / 1024 | **✗ cap breach** — system peak 5319 MiB, `SIGKILL` before health |
| 4096 / 1024 | **✗ cap breach** — same 5319 MiB, client 2509 / NVIDIA 7745 |

The `-b 4096` half is free (the logical batch does not drive allocation), but
`-ub 1024` grows the compute buffer enough to breach the 5000 MiB cap even
though the trunk is unchanged — so 512 is the largest usable micro-batch at this
configuration. Combined with the depth-4096 sweep (where the default 2048/512
beat every smaller micro-batch), **`-b 2048 -ub 512` is pinned from both sides**.

**A smaller ubatch does not buy layers** — `results/ub256_fit.jsonl`. The 1070
refuses `-ngl 32` at 128k with `allocating 901.25 MiB on device 0` (compute pp
buffers), so `-ub 256` was tried as a way to shrink that buffer and offload more:

| `-ngl` | `-ub` | outcome |
|---|---|---|
| 30 | 256 | ok — client 3158, NVIDIA 7861, 4.591 t/s |
| 32 | 256 | ✗ `allocating 799.25 MiB on device 0: cudaMalloc failed` |
| 34 | 256 | ✗ same |

Halving the micro-batch shrank the pp compute buffer by only 11 % (901 → 799
MiB) because it is dominated by the flash-attention workspace, which scales with
`n_ctx`, not with the ubatch. The `-ngl` ceiling is therefore unchanged, and
trading prefill rate for it is pointless.

### Split modes other than `-sm layer` are unavailable **[source]**

A parallelized split (`-sm row`, `-sm tensor`) would have put *both* GPUs on
every layer — the one structural change that could have attacked the 73-minute
prefill, which is pipelined and therefore single-GPU at a time. It cannot be
used on this build:

```
$ llama-completion … -dev CUDA0,Vulkan0 -sm row -ts 6,1 -ngl 20 -c 8192 …
E llama_model_load: error loading model: device CUDA0 does not support split buffers
```

(`logs/split-mode-row.log`, exit 1 after 1.2 s, no health.)

Row/tensor split requires each backend to export
`ggml_backend_split_buffer_type`; `llama-model.cpp:1175` throws exactly this
message when `ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type")`
returns nothing. Of the in-tree backends **only SYCL implements it**
(`ggml-sycl.cpp:28` → `ggml_backend_sycl_split_buffer_type`; zero occurrences in
`ggml-cuda.cu` and `ggml-vulkan.cpp`). `--fit` refuses the mode too
(`llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort`). Not a
tuning problem — there is no code path.

### `--fit`: the runtime derives the layer budget itself **[clean]**

llama.cpp carries its own fitter (`common/fit.cpp`), on by default, which
projects per-device weight + KV + compute + *draft* memory and picks
`n_gpu_layers` and the tensor split — provided neither is set by the user, in
which case it aborts (`n_gpu_layers already set by user to 32, abort`, the
warning every `split_fit` rung prints). The display cap can be encoded as a
per-device margin: `-fitt` is "leave at least this much free", so
`vram_total - CAP` on the Vega expresses the cap *baseline-independently*,
because the fit already sees the desktop's usage in `free`.

`scripts/split_fit.py --autofit` drives it (omits `-ngl`/`-ts`, passes
`--fit on -fitt`). At 128k + MTP, `-fitt 256,3176`:

| | fit chose | client MiB | NVIDIA MiB | short-prompt gen t/s |
|---|---|---|---|---|
| formula (shipped) | 28 (25/4) | 3384 | 7541 | 4.39 |
| `--fit` | **28** (25/4) | **3383** | **7525** | 4.42 |
| `--fit`, rerun | **30** (25/5) | 3648 | 7479 | 4.63 |

* **It derives the shipped configuration.** Same layer count, same split, peaks
  within 2 MiB of client VRAM, and its projection tracked measurement closely
  where it can be checked: it predicted CUDA0 25 layers / 7504 MiB against a
  measured NVIDIA peak of 7479, and Vulkan0 5 layers / 3640 against a measured
  client 3648. (The fit is *pessimistic* on the 1070 and accurate on the Vega.)
  The full fit trace — targets, the per-device search, and the final assignment —
  is in `logs/split_fit-auto.log` under `-lv 4`.
* **It is adaptive.** Sweeping the margin — i.e. simulating a heavier desktop —
  the fit gives up layers instead of breaching the cap, which is the one thing
  the formula cannot do (`results/autofit_sweep.jsonl`, all `violation false`):

  | `-fitt` (1070, Vega) | Vega allowance | fit chose | client MiB | NVIDIA MiB |
  |---|---|---|---|---|
  | 256,3176 | 5000 | 28 | 3383 | 7525 |
  | 256,3176 (rerun) | 5000 | 30 | 3648 | 7479 |
  | 256,3688 | 4488 | 26 | 3068 | 7553 |
  | 256,3900 | 4276 | 25 | 2467 | 7615 |
  | 256,4176 | 4000 | 26 | 2467 | 7615 |
  | 256,5176 | 3000 | 20 | 1123 | 7501 |

* **But it is discrete and jittery, and at 30 layers it spends the reserve.**
  Two runs with identical margins and a 10 MiB difference in free Vega memory
  (7059 vs 7069) chose 28 and 30 layers; the margin sweep is non-monotonic
  (3900 → 25 layers, 4176 → 26). And the extra two layers cost the drift
  headroom the formula keeps: client 3648 leaves ~350 MiB of desktop tolerance
  against the cap where the formula's 3384 leaves ~620. That is why `serve.sh`
  keeps the deterministic formula as its default and exposes this as `FIT=1`;
  it now also auto-falls back to `--fit` (with a warning) when the live display
  baseline exceeds ~1200 MiB, where the fixed `-ngl` would otherwise breach the
  cap. An explicit `FIT=0`, or `NGL=`/`TS=`, keeps the formula.
* **Failure mode, if the fit cannot satisfy the margins:** it logs a warning and
  leaves `n_gpu_layers` at its default, which is `-1` = *all* layers
  (`llama_model::n_gpu_layers()` → `hparams.n_layer_all + 1`). The load then
  fails loudly in `cudaMalloc` rather than silently over-committing the display
  GPU — but it is a load failure, not a graceful degrade.

### Traps

* **A `models.yml` custom provider without `apiKey` disables *all* custom
  providers.** Adding the `llama.cpp` override produced `Warning: models.yml
  validation failed — custom providers disabled` and `Validate(models) error:
  Provider llama.cpp: "apiKey" is required when defining custom models`, which
  silently dropped the `huggingface` provider's 140 models as well — including
  the then-active default role. `apiKey: llama.cpp` (any literal; llama-server
  ignores `Authorization`) fixes it. Check with `omp models --json`, which prints
  the effective window per model.
* **`llama-bench` cannot measure a combined split.** Its `-dev` lists devices to
  benchmark *separately*: it loaded the model twice, once CUDA-only and once
  Vulkan-only (two independent 5172 MiB buffers). A `-ngl 44` attempt "OOM'd"
  because it was 44 layers on one card. Use `llama-cli`/`llama-completion`/
  `llama-server`, where `-dev` is a real device list.
* **`-ts` is not honoured as written.** `-ts 2,1` breached the display cap while
  `-ts 4,1` fit, and a requested `-ts 6,1` at `-ngl 32` assigned 28 layers to
  CUDA0 and 4 to Vulkan0 — 7:1, not 6:1 (`load_tensors: layer N assigned to
  device`, `-lv 5`). Non-layer tensors appear to land on the primary device.
  Tune against the two VRAM counters, do not trust the ratio.
* **llama-server's own `-np` default is 4, and it costs ~570 MiB on the 1070.**
  Measured at 128k, `-ts 6,1 -ngl 28` with the Vega draft: NVIDIA peak 7541 MiB
  at `-np 1`, 7701 at 2, **8117 at 4** — and at 4 a real `/v1/chat/completions`
  request aborted the server in `ggml_cuda_pool_vmm::alloc` inside
  `launch_fattn` (SIGABRT, exit −6, NVIDIA peak 8189 of 8192). `-np 4` at
  `-ngl 26` is 7793 and at 24 is 7259. **Every measurement in this file is
  `-np 1`** — the 128k-context figures are *one* 128k slot, not the two 64k slots
  `serve.sh` now defaults to, and they are the reason `-np` is passed explicitly
  rather than left to llama-server's own default of 4.
* **`guard.py` needed extending.** It read only `card0` sysfs, so it was blind to
  the 1070. It now reads NVIDIA VRAM through NVML via `ctypes` (microseconds;
  `nvidia-smi` costs ~150 ms per spawn) and records `nvidia_vram_peak_mib`. The
  5000 MiB cap still governs the display GPU only.
* **`llama-fit-params` cannot project an MTP draft.** It is the cheap way to ask
  the fitter what it would pick (it loads with `no_alloc`, ~5 s, no VRAM), but
  its argument set excludes the speculative flags: `error: invalid argument:
  --spec-type`. Use `scripts/split_fit.py --autofit` instead, which goes through
  `llama-server` and therefore fits the trunk and the draft together.
* **`-sm row`/`-sm tensor` fail on the first device, not the second.** The error
  names `CUDA0`, which reads like a CUDA problem; it is a backend-capability
  check, and Vulkan has the same gap (see "Split modes other than `-sm layer`").

## Disk-spill MoE: Swift-1.5-Qwen3.8-Flash-Next IQ3_S **[clean]**

Can a model far larger than RAM+VRAM run here by spilling experts to the NVMe?
Yes — measured. [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
IQ3_S is **83.74 GB** (two shards, SHA256-verified against the repo's
`SHA256SUMS`) — a ~200B-parameter MoE (512 experts, **10 routed + 1 shared
active per token**, `moe_intermediate_size` 640, 48 layers, hybrid
linear/full attention with full attention every 4th layer and 2 KV heads, so
the KV cache is tiny). Combined memory here is ~55 GB (39 GiB RAM + 8176 MiB
Vega + 8192 MiB eGPU), so no tier of that repo fits — IQ3_S is 29 GB over even
with the eGPU attached.

The mechanism is llama.cpp's `-cmoe` (`--cpu-moe`): all expert weights stay on
the CPU as `mmap` file pages, attention/embeddings/output go to the GPU
(`-ngl 99`), and each token touches only ~11 of 512 experts (~2 MB each at
3.4 bpw), so the per-token read set is ~2 GB against an 84 GB file. NVMe
measured **2.3 GB/s** (direct read). `scripts/bench_iq3s.sh` measures it;
raw per-arm results in `results/iq3s_spill.jsonl`. One 5240-token prompt,
128 generated tokens, one rep per arm (A repeated twice), desktop light
(~1.2 GiB of the Vega), **no `guard.py` in the loop** — peak system VRAM is
sampled by the script instead, so the VRAM column is comparable to the caps
but nothing was killed at them:

| arm | flags | prompt t/s | gen t/s | peak system VRAM | MemAvailable after |
|---|---|---:|---:|---:|---:|
| A | `-cmoe` (demand paging) | 15.34 / 15.24 | **5.08 / 4.95** | 6329 / 5795 MiB | 32.5 / 31.8 GiB |
| B | + `--moe-cache-mib 3072` | 12.68 | 2.51 | 8161 MiB | 30.6 GiB |
| C | B + `--moe-cache-cpu-share 1.0` | 13.29 | 4.42 | 7978 MiB | 31.1 GiB |
| A, guard-safe | `-ub 256 -c 6144` | 12.53 | 5.13 | 5699 MiB | 31.9 GiB |
| A, `-ub 128` | `-ub 128 -c 5632` | 10.02 | 5.25 | 5676 MiB | 31.7 GiB |
| A, `-b 256` | `-b 256 -ub 256 -c 6144` | 13.00 | 5.22 | 5744 MiB | 32.1 GiB |

Conclusions:

* **Plain demand paging wins and is genuinely usable: 5.0 t/s generation and
  15.3 t/s prompt for a 200B MoE streamed from disk** — generation on par with
  the 27B eGPU split (6.2 t/s) and well above the Vega-only 27B path (3.4 t/s),
  at 5× the parameter count. The 10/512 expert sparsity is what makes it work:
  generation barely touches the disk (the hot-expert working set fits in the
  ~30 GiB of page cache, and routing skew concentrates it further), so the
  earlier I/O-bound estimate (~1–2 t/s) was too pessimistic.
* **Prefill is the cost.** A batch touches most of the 512 experts, so the
  first prefill streams the whole 84 GB: 5240 tokens in ~342–414 s
  (15.3/12.7 t/s). Every context change pays a proportional price; the 27B
  prefills the same prompt in ~2 min at 42 t/s. Context checkpoints
  (`-ctxcp`) apply here too and are the mitigation.
* **The MoE expert cache hurts on this host.** `--moe-cache-mib 3072` (arm B)
  lost 26 % prompt and half the generation against arm A while peaking at
  8161 of 8176 MiB — VRAM pressure plus per-layer cache upload/eviction churn
  costs more than CPU expert compute saves when the host path is already
  fast. `--moe-cache-cpu-share 1.0` (arm C, misses computed on CPU instead of
  uploaded) recovers most of it but still loses to plain `-cmoe`. Do not
  enable the cache for this model here.
* **The display-GPU cap is the real constraint, not speed.** Arm A peaks at
  5795–6329 MiB against the 5500 MiB `guard.py` cap (the desktop was light;
  ~1.2 GiB of the Vega). Shrinking `-ub` 512→256→128 barely moves the peak
  (6329 → 5699 → 5676 MiB; `-b 256` 5744 MiB) and costs prompt throughput
  (15.3 → 12.5 → 10.0 t/s; `-b 256` recovers 13.0) while generation stays
  ~5.1–5.2 t/s — the peak is dominated by fixed
  costs (non-expert weights, graph, batch buffers), not the micro-batch. At
  the shipped `CAP=5500` a guarded run of this model needs a lighter desktop
  or a raised cap; the model+compute footprint itself is ~4.5 GiB.
* **RAM never binds.** `MemAvailable` stayed ≥ 30.6 GiB in every arm — the
  mmap'd weights are reclaimable page cache, so `guard.py`'s RAM floor is a
  non-issue on this path, unlike the 27B's `dio` mode.

### The -ngl ladder and the 128k depth breach **[clean]**

Two constraints surfaced when the spill default was first set to `-ngl 99`:

* **System VRAM grows during deep prefill.** A 128k-context probe
  (`CTX=131072`, `-ngl 99`, 42k-token prompt built from `long_prompt.txt` ×8)
  idled at 6981 MiB, read 7005 MiB at 24k depth, and was killed by
  `guard.py` at **7620 MiB (cap 7600) at 31k depth** — `vram_violation: true`,
  RAM never below 32.7 GiB available (`results/` guard summary in the run
  log). The ~650 MiB growth is depth-driven workspace, not context
  allocation: it appears on the first deep request at any context size
  (the 8k arms below show +450–550 MiB at 5240 depth). A GPU-resident spill
  config therefore cannot be *filled* under a display-safe cap, whatever its
  idle footprint. Prefill degraded 14.3 → 9.6 t/s from 2k to 31k depth.
* **The fix is `-ngl`, and it is nearly free below 99**
  (`scripts/bench_ngl_spill.sh`, `results/ngl_spill.jsonl`; CTX 8192,
  5240-token prompt, 128 gen, one rep, desktop ~1.2–1.5 GiB, measurement cap
  7000 — not the shipped cap):

| `-ngl` | idle system VRAM | peak | prompt t/s | gen t/s |
|---|---:|---:|---:|---:|
| 99 | 5530 | 6450 | 12.28 | 1.52* |
| 80 | 5593 | 5731 | 13.17 | 5.09 |
| 60 | 5718 | 5731 | 13.03 | 5.13 |
| 40 | 4970 | 4985 | 12.49 | 4.70 |
| 20 | 3419 | 3945 | 11.03 | 4.14 |
| **0** | **1430** | **1440** | 9.80 | **3.38** |

  *arm 99 ran first on a cold expert page cache (the 84 GB had been evicted by
  the 128k probes); its true generation is ~5.1 t/s, as arms 80/60 show.

  Below `-ngl 99` the depth-growth step disappears (peak ≈ idle + ≤140 MiB),
  generation loses ≤8 % down to `-ngl 40`, and `-ngl 0` — pure CPU — leaves
  the model holding **zero VRAM** (idle = desktop alone) at 3.38 t/s
  generation, still 2.3× the 27B Vega-only path (1.4 t/s). Context becomes
  RAM-bound (KV ~14.5 KiB/token measured across the 8k→128k idle delta:
  5242 → 6981 MiB for 120k tokens) instead of VRAM-bound.

**Cutover (2026-11-15, revised same day):** the spill default is `-ngl 0` —
`-cmoe --fit off -ngl 0`, `CTX=32768`/`NP=1` (one 32k slot), `-ub 256`,
`CAP=5500` (the repo-standard kill line; the model holds no VRAM, so the cap
only backstops), `MTP=0`, no mmproj (text-only). Smoke-tested under
`guard.py`: health, correct arithmetic (19×27=513), 3.41 t/s generation,
system VRAM 1439 MiB at idle. The display GPU — including under gaming — is
never contested: the server is the one process that cannot take VRAM away
from the desktop. `NGL=80`/`60` restores ~5.1 t/s at ~5.7 GiB system VRAM for
a light desktop; with the eGPU attached the spill path passes `-dev CUDA0`
(the 27B path keeps `CUDA0,Vulkan0`), so `NGL=` layers land on the 1070 alone
and the Vega stays desktop-only — unmeasured, verify on first attach. The 27B
path stays available via
`MODEL=models/Qwen3.8-27B-UD-Q4_K_M.gguf ./serve.sh`. Both clients' local
entries were retargeted (`~/.pi/agent/models.json`,
`~/.omp/agent/models.yml`: `Swift-1.5-Qwen3.8-Flash-Next`,
`contextWindow: 30720`, text-only) — those files live outside this repo and
are not committed. **Revised:** the spill default's `-ngl` now follows the
eGPU — `-ngl 20` on the Vega without it (4.14 t/s gen, peak 3945 MiB system
VRAM incl. desktop; fits the 5500 cap even at the heavy desktop baseline,
but under gaming guard.py kills the server and `NGL=0` is the gaming-proof
rung at 3.38 t/s / zero model VRAM), `-ngl 80` on the 1070 alone
(`-dev CUDA0`, ~5.1 t/s) with it; `NGL=` overrides both. The 80-layer-on-1070
combination is unmeasured (eGPU unplugged); verify on first attach.

Reproduce: `./scripts/bench_iq3s.sh` (arms A/B/C; `ARMS=`, `UB=`, `BATCH=`,
`CTX=`, `CACHE_MIB=` override) and `./scripts/bench_ngl_spill.sh`
(`NGLS=`, `CTX=` override). Shards in `models/iq3s/`, downloaded with
`scripts/dl_parallel.sh` (12 range streams; HF caps ~30 MB/s per IP, so
parallel streams do not multiply throughput — 84 GB takes ~45 min).

## Serving (`llama-server`)

`serve.sh` runs `llama-server` under `guard.py`, which polls system-wide
VRAM every 50 ms and `SIGKILL`s the process group above `CAP` (default
5500 MiB) and when `MemAvailable` falls below `MIN_AVAIL` (2048 MiB), so the
display GPU and the box are protected by measurement rather than arithmetic.
The eGPU is optional: with `/dev/nvidia0` bound and a CUDA0 backend built the
model is split `-dev CUDA0,Vulkan0 -sm layer`; without it the device list is
`-dev Vulkan0`, `--fit` converges to `offloaded 0/66` (see the block at `FIT_ON`
in `serve.sh`) and the Vega runs only the MTP draft.

Defaults: `-a Qwen3.8-27B -c 131072 -np 2 -t 8 -dev <...> -sm layer --fit on
-lm mmap -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on`, plus MTP with the draft
head **on the Vega 10** (`--spec-type draft-mtp -md
models/mtp-Qwen3.8-27B-Q4_0.gguf -devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0
--spec-draft-n-max 6 --spec-draft-p-min 0.5`). `-c` is the shared pool —
`CTX=131072` with `-np 2` is **65536 per slot**, so a client's `contextWindow`
must say 65536 (pi's `~/.pi/agent/models.json` does). `MTP=0` disables
speculation; `NGL=`, `TS=`, `NP=`, `DEVD=`, `NGLD=`, `DNMAX=`, `DPMIN=`,
`CTX=`, `LM=`, `THREADS=` override. `--fit` is **always on** and re-derives
`-ngl` and the split from live free VRAM against a `-fitt "$FITT_CUDA,$VEGA_MARGIN"`
margin (`VEGA_MARGIN` = `vram_total - FIT_CAP`, i.e. 3576 MiB at the shipped
`FIT_CAP=4600`): 28-30 layers at a 128k pool with `-np 1` and the eGPU,
**26 with `-np 2`** (it accounts for the second sequence's compute buffers:
CUDA0 6876 MiB used, 472 free, client 3284), 0 without the eGPU. Setting
`NGL=` or `TS=` turns the fit off, because it aborts rather than honour
either. `serve.sh` forwards `SIGINT`/`SIGTERM` to the child, so Ctrl-C
actually stops the server.

The smoke tests below were taken on the eGPU path before the `--fit`/`mmap`
cutover, when `CAP` was 5000 MiB and the layer count came from a formula
rather than from the fit; they are kept for the teardown and client numbers.

```
./serve.sh                       # → http://127.0.0.1:8080, 128k context + MTP
curl -sf localhost:8080/health           # ok after a ~13 s load
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Reply with exactly: pong"}],"max_tokens":64}'
```

Smoke-tested end to end at the shipped defaults (Vega draft, `-ts 6,1 -ngl 28
-np 1`, 128k): `/health` ok after a 12.4 s load, the completion returns
`content: "pong"` (`predicted_per_second` 4.97, `draft_n_accepted` 20 of 33),
`exit_code 0`, `vram_violation: false`, peak **4523.1 MiB** of the 5000 MiB cap
(client 3383.1 MiB, RSS 11 354.2 MiB, NVIDIA 7519.3 of 8192 MiB), and a clean
teardown (`SIGTERM` to the guard leaves `pgrep -c llama-server` at 0). Re-run
after the `FIT` refactor it reproduced to the MiB: health 12.2 s, `pong`,
4.996 t/s, 20/33, peak 4480.6, client 3383.1, NVIDIA 7519.3, no violation.
Qwen-3.8-27B is a thinking model, so a `max_tokens` smaller than the reasoning
trace returns an **empty `content`** with everything in `reasoning_content` —
budget for the trace or the visible answer is truncated away.

With the fit granted a wider margin on the same host it picked **30 layers**
(25/5): health 16.1 s, `pong`, 4.634 t/s, 20/33 accepted, peak **4738.3 MiB**,
client 3648.2, NVIDIA 7479.3, no violation. Faster, and 262 MiB closer to the
cap — the trade the section above measures. The knobs are now `FIT_CAP`
(what the fit is allowed to use) and `FITT_CUDA` (the eGPU's own margin).

Smoke-tested again at the shipped `-np 2` default, this time through the real
client rather than curl: `/health` ok after 12.4 s, `/props` reports
`n_ctx = 65536, total_slots = 2`, and `pi -p 'Reply with exactly: pong'` — pi
being the agent configured against `127.0.0.1:8080`, with its full system prompt
and tool schemas — exits 0 after 122.7 s with `pong`. Server `exit 0`,
`vram_violation: false`, peak **4551.5 MiB** (client 3285.5, NVIDIA 7701.3 of
8192). The same client run is what fixed the number in pi's `models.json`:
`contextWindow` 65536, since the server rejects anything above the slot with
`input (N tokens) is larger than the max context size`.

Without an explicit `-np` — i.e. llama-server's own default of 4 — the server
aborted on that same request at a 128k pool and `-ngl 28`: `exit_code -6`
(SIGABRT), NVIDIA peak 8189 of 8192 MiB, `ggml_cuda_pool_vmm::alloc` inside
`launch_fattn`. That is why `serve.sh` passes `-np` explicitly; see the `-np`
trap above.

`guard.py` forwarding signals is load-bearing: the child is started with
`start_new_session=True`, so before the fix a Ctrl-C on `serve.sh` killed only
the guard and **orphaned `llama-server` holding ~3 GB of the 5 GB budget**.

### Several sessions at once (Vega-only path) **[clean]**

The box was serving without the eGPU for these runs, i.e. the shipped
`offloaded 0/66` path with the whole trunk on the CPU. `results/
cpu_concurrency.jsonl` and `results/cpu_rotation.jsonl`, one server per NP
value, `-np 2` unless stated. Host load drifted (loadavg 3-13 across the runs,
the desktop and a user job on the CPU), so arms were interleaved within one
server and the ratios are the number to trust.

Throughput that is *not* concurrency-related, measured at `-ngl 0` (`llama-bench
-lm mmap`, depth 0, `-p 256 -n 32 -r 1`):

| arm | pp t/s | tg t/s |
|---|---|---|
| `-t 8` (shipped) | 42.72 | 1.40 |
| `-t 12` | 41.93 | 1.54 |
| `-t 16` | 35.08 | 0.90 |
| `-b 2048 -ub 2048`, `-p 2048` | **71.24** | — |
| `-b 2048 -ub 512` (shipped), `-p 2048` | 63.85 | — |
| `-ub 1024`, `-p 2048` | 63.60 | — |
| Q3_K_XL, `-t 8` | 53.46 | 1.54 |
| Q2_K_XL, `-t 8` | 59.26 | 1.77 |

* **`-t 8` stands, `-t 16` is still −36 %**, as on the split: the all-CPU path
  does not change the thread conclusion.
* **`-ub 2048` is not usable through `serve.sh` even though it is 12 % faster in
  `llama-bench`.** The micro-batch also sizes the *draft's* buffers, and the
  draft runs on the Vega: with `UBATCH=2048` the guarded run peaked at
  **5649 MiB of the 5500 MiB cap** and was `SIGKILL`ed (`exit_code -9`,
  `vram_violation: true`, client 2650.7 MiB against 2095.7 at `-ub 512`).
  `-ub 1024` buys nothing measurable and would spend the same headroom.
* **A smaller quant is a smaller win without the GPU**: Q3_K_XL +10 %
  generation / +25 % prompt, Q2_K_XL +26 % / +39 %, against +13.7 % / +61.3 %
  perplexity ([Quant comparison](#quant-comparison-clean)). Offloading is what
  made a smaller quant worth +52 % on the split; here it only shrinks the bytes
  the CPU streams.

Concurrency, realistic prose (a 3.6 k-char excerpt continued for 48 tokens,
`cache_prompt: false`, draft acceptance 41-59 %):

| arm | total gen t/s | per-stream gen t/s |
|---|---|---|
| C=1 | 1.022 | 1.022 |
| C=2 | **1.515** | 0.88 |
| C=1 (repeat) | 1.056 | 1.056 |
| C=2 (repeat) | **1.467** | 0.81 |

Concurrency on 100 %-acceptance filler, which is where MTP lives:

| arm | total gen t/s | per-stream |
|---|---|---|
| MTP on, C=1 | 4.28 | 4.28 |
| MTP on, C=2 | 2.75 | 1.38 |
| MTP off, C=1 | 1.28 | 1.28 |
| MTP off, C=2 | 1.97 | 0.98 |
| MTP off, `-np 4`, C=4 | 1.67 | 0.42 |

* **A second session buys total throughput on this path** — ×1.4-1.5 on
  realistic content, where the split measured slots as fairness only (91.4 s
  serialized vs 100.0 s concurrent). Batching two sequences per step amortizes
  the weight stream, which is the CPU's cost.
* **It is not ×2**: each stream drops to ~0.8 of solo. Two streams ≈ 1.5 t/s
  total on prose.
* **MTP's per-stream win shrinks under concurrency.** With drafts that always
  land, one stream is 4.28 t/s and two are 2.75 in total — a second stream is
  *worse* than one speculated stream. Drafting is per-slot and serial, so the
  batching bonus mostly pays for the drafts. On low-acceptance content the two
  configurations tie (1.515 vs 1.467).
* **`-np 4` is worse than `-np 2` on both axes** (total 1.67 vs 1.97, per
  stream 0.42 vs 0.98, prefill 7-9 t/s against 33) *and* it halves the slot to
  32768. Do not raise `-np` to add sessions.
* **A third session does not pay a re-prefill.** Three unrelated 2.1 k-token
  transcripts rotating through the two slots: the returning sessions resumed
  with `prompt_n = 4` in **5.3 s / 5.4 s**, against 56.5-65.8 s for the first
  full prefill — llama-server keeps the evicted slot's state in the host prompt
  cache (`--cache-ram`, 8192 MiB by default). So N sessions round-trip through
  2 slots at the cost of a state restore; the 8 GiB cache is what bounds how
  many, and on this box it competes with the 16.4 GB of mmap'd weights.
* The shipped config on this path sits at **client 2095.7 MiB** of the 5500 MiB
  cap and **7971 MiB** of `MemAvailable` (`results`-side guard summary), i.e.
  `NEED_MIB` 10240 is the right pre-flight. Pinning layers instead of letting
  the fit decide is unaffordable at the current desktop baseline: `NGL=2` was
  **killed at load** (system peak 5774.9 MiB, `exit_code -9`) where `--fit`
  peaked at 5190.4 MiB.

## Agentic-coding profile: growth, compaction, slots **[clean]**

On the eGPU path at 128k (`-ngl 28 -ts 6,1 -np 1`, MTP on the Vega), driving
`/completion` with `cache_prompt: true` on `data/long_prompt.txt` (4000 chars ≈
1546 tokens), `n_predict` 4:

| request | `prompt_n` | `prompt_ms` |
|---|---|---|
| A (1546 tokens) | 1546 | 41 432 |
| **A + 172 tokens appended** | **172** | **11 519** |
| A again (slot holds A+ext) | 4 | 983 |
| A with 2000 chars rewritten in the middle | 1556 | 42 644 |
| the same rewrite, `--cache-reuse 256` | **1556** | 42 644 |

* **Growth is nearly free.** Prefix caching is on by default (`--cache-prompt`
  default enabled), so an append-only transcript pays for the new tokens, not the
  history — 11.5 s instead of a 41.4 s re-prefill, and re-sending the same prompt
  costs 1 s. The marginal cost of a turn is set by the depth-dependent prefill
  rate (36.95 t/s at 5.2k depth, 29.79 t/s at 130k), i.e. ~30-70 s per 1-2k-token
  tool result at the deep end.
* **Compaction resumes from a checkpoint — but only on the chat path, and only
  as far back as `-cms` allows.** The earlier claim here ("compaction pays full
  price") was an artefact of the probe, not a property of the model; see
  "Context checkpoints need `message_delimiters`" below. What is true: the KV
  shift path is dead (`--cache-reuse 256` measured *identical* to reuse off), and
  nothing persists to disk (`--slot-save-path` unset), so a server restart is a
  cold prefill.
* **The context ceiling is enforced, not silent.** A prompt longer than the
  slot's context is rejected — `input (N tokens) is larger than the max context
  size (M tokens)`, `ERROR_TYPE_EXCEED_CONTEXT_SIZE` — and with
  `--context-shift` disabled (the default) running out mid-generation sets
  `truncated: true` and stops. A client that only grows must compact on its own
  schedule; it will not be quietly truncated.
* **Parallel agents are the trade the default now makes: 2 slots, 64k each.**
  `-c` is a shared pool divided by `-np`, and the extra sequences need compute
  buffers the 1070 does not have:

  | `-np` | `n_ctx_slot` at `-c 131072` | two concurrent 1135-token requests | per-request gen t/s |
  |---|---|---|---|
  | 1 | 131072 | 91.4 s wall — the second waited 44 s behind the first | 2.90 / 4.05 |
  | **2 (shipped)** | **65536** | 100.0 s wall, both progressing | 1.39 / 1.56 |
  | 4 | **32768** | — (NVIDIA 8093 of 8192 MiB at load; a real request has aborted in `ggml_cuda_pool_vmm::alloc`) | — |

  Slots buy *fairness*, not throughput: the two requests took the same wall time
  together either way (91.4 s serialized vs 100.0 s concurrent), because the box
  is CPU/GPU-bound on one model. The pool cannot be grown to compensate —
  `-c 262144 -np 2`, i.e. two slots at the full 128k, **does not load**
  (`results/np2_fit.jsonl`: health timeout, exit 1 at `-ngl 28`) — so the choice
  is 2 x 64k, 1 x 128k or 4 x 32k, and the *client* has to be told which: pi's
  `~/.pi/agent/models.json` carries `contextWindow: 65536` for exactly this
  reason, since a request above the slot is rejected outright. Under `FIT=1` the
  fitter also gives up two layers for the second sequence (26 rather than 28).
* **Subagents are the worst case for the cache.** Each child's transcript
  diverges early from the parent's, so the shared prefix is small and every child
  pays a near-full prefill; alternating parent and child across two slots thrashes
  both slots' KV. `--cache-ram` (8192 MiB of host RAM, default) plus
  `--cache-idle-slots` exist to restore *idle* slots, but `/slots` reported
  `n_prompt_tokens_cache: 0` in every probe above, including at `-np 2` — nothing
  was held in RAM.
* **The local model is configured for 58k of the 64k slot in both clients**,
  which is what keeps a turn from overrunning the slot. In both, its *entry* is
  pinned at 58k; whether it is the default differs — pi defaults to the cloud
  model and selects the local one with `--model qwenrunner/Qwen3.8-27B`, while
  omp's `llama.cpp` provider is the local model outright:
  * **pi** — `~/.pi/agent/models.json`: `contextWindow: 59392`, i.e. 58k with 6k
    left under the slot for tool-call output.
  * **omp** — auto-discovers the server at `http://127.0.0.1:8080`
    (`LLAMA_CPP_BASE_URL` overrides) as provider `llama.cpp`, and reports the
    server's raw per-slot context as **both** `contextWindow` and `maxTokens`
    (65536/65536, i.e. no output budget at all). `~/.omp/agent/models.yml`
    overrides that one model to 59392/16384. Measured end to end:
    `omp -p 'Reply with exactly: pong' --model llama.cpp/Qwen3.8-27B` → exit 0,
    `pong`, a 7766-token prompt prefilled at 35.66 t/s (216 s) then 23 tokens
    generated at 3.28 t/s with 0.89 draft acceptance, `truncated = 0`.
  * **tumwater** — the two fleets on this box name the local model as their free
    `fallback` (`"fallback": "qwenrunner/Qwen3.8-27B"`) with no primary pinned, so
    role ticks run pi's default and fall back to the local server when it fails
    with provider-class errors. Only a pair pi's catalog prices at zero is
    accepted as a fallback, and this one is priced 0/0/0/0.
* **`serve.sh` passes `-a/--alias Qwen3.8-27B`.** Without it the API advertises
  the .gguf *path* as the model id, which is what omp's discovery then shows as
  the selector (`llama.cpp//home/zach/qwenrunner/models/Qwen3.8-27B-UD-Q4_K_M.gguf`).
  The alias is advisory — llama-server ignores the request's `model` field, so a
  client still sending an older id gets 200 (measured both ways), not an error.

### Context checkpoints need `message_delimiters` **[clean]**

The agentic probe above re-prefilled a mid-transcript rewrite in full and the
conclusion drawn from it was that compaction pays full price. That is wrong for
the path the clients actually use. `results/ckpt_probe.jsonl` — a raw
`/completion` prompt, `cache_prompt: true`, 50000 chars (~11.5k tokens) with a
2000-char block rewritten at char 47000 (~11.1k tokens), one server per arm:

| arm | req1 `prompt_n` | req2 `prompt_n` | req2 ms |
|---|---|---|---|
| `-ctxcp 32 -cms 8192` (shipped) | 11557 | **11559** | 285785 |
| `-ctxcp 32 -cms 2048` | 11557 | **11559** | 286070 |
| `-ctxcp 0` (control) | 11557 | **11559** | 302284 |

All three identical, and `-lv 4` says why: the only checkpoints that existed
were the pair the server *always* makes near the end of the prompt
(`server-context.cpp:3838`, offsets `4+n_ubatch` and `4`) at `[11040,11040]` and
`[11552,11552]` — both at or past the divergence at 10812, so both were
correctly rejected and it printed `forcing full prompt re-processing due to lack
of cache data (likely due to SWA or hybrid/recurrent memory)`.

**Mid-prompt checkpoints are gated on `spans.is_user_start(...)`
(`server-context.cpp:3828`, `:3885`), and `spans` is built from the request's
`message_delimiters` field.** A raw `/completion` prompt carries none. Every
chat request does: the differential autoparser derives them from the template's
`assistant_start`/`user_start` (`common/chat.cpp:1363-1370`), so pi and omp —
which post to `/v1/chat/completions` — are on a different path from the probe
that produced the old conclusion.

Retested with the delimiters sent explicitly on `/completion`
(`results/ckpt_chat_probe.jsonl`; a 10-turn Qwen-format transcript, 6630 tokens,
the *user* content of turn 8 rewritten — `prompt_n` is a deterministic token
count, so single reps are decisive here):

| arm | req1 `prompt_n` | req2 `prompt_n` | req2 ms | trace |
|---|---|---|---|---|
| `-ctxcp 32 -cms 8192` (shipped) | 6630 | 6647 | 186706 | checkpoints at `[11]`, `[6078]`, `[6142]`, `[6654]` |
| `-ctxcp 32 -cms 2048` | 6630 | **1943** | **63880** | `restored context checkpoint (pos_min = 4715, n_tokens = 4716, n_past = 4716)` |
| `-ctxcp 0` (control) | 6630 | 6659 | 169676 | `forcing full prompt re-processing` |

* **The mechanism works, and it is worth 3.4× on a 6.6k-token transcript**
  (6630 → 1943 tokens of re-prefill, 170 s → 64 s). The checkpoint is created at
  a user-message start, so this is a *transcript-shaped* win: it fires where a
  coding agent rewrites the middle of its history.
* **The shipped default is too coarse to help at this depth, and that is a
  spacing artefact, not a mechanism failure.** With `-cms 8192` and user turns
  ~2.85k tokens apart, the nearest checkpoint before the divergence was at token
  **11** — so the "resume" was a full re-prefill with extra bookkeeping. With
  `-cms 2048` the checkpoint at 4715 was reachable. `-cms` therefore sets the
  *bound* on compaction cost: the resume point is at most `-cms` tokens before
  the divergence.

The same probe at **12.2k depth** (`results/ckpt_depth_probe.jsonl`, 1.23k-token
turns so that turn boundaries fall past the 8192 spacing, rewrite in turn 9 of
10) shows the shipped default working, because now there *is* a checkpoint
before the divergence:

| arm | req1 `prompt_n` | req2 `prompt_n` | req2 ms |
|---|---|---|---|
| `-ctxcp 32 -cms 8192` (shipped) | 12214 | **3952** | 111020 |

* **3.1× off the re-prefill at the shipped setting** — 12214 → 3952 tokens,
  318 s → 111 s, resuming from the checkpoint at 8262. `-cms 8192` was never the
  problem; a 6.6k prompt was.
* **At the shipped 128k depth this bound is the whole story.** A compaction at
  depth re-prefills at most `-cms` tokens instead of 130 729 (73 min) — ~8k
  tokens, ~3.5 min, at the default. **Still unmeasured at 130k** (that is a
  73-minute run), but the mechanism is now measured at both 6.6k and 12.2k and
  the bound follows from the checkpoint spacing, not from the depth.
* **Cost is host RAM, not VRAM.** Each checkpoint is a `std::vector<uint8_t>` of
  the sequence's recurrent state — measured `size = 149.6-157.1 MiB` for this
  model — so `-ctxcp 32` caps the bill at ~5 GiB of the 39 GiB box, and
  `-cms 2048` fills that cap sooner than `-cms 8192` does. VRAM peaks were
  4738-4893 MiB in every arm, i.e. unchanged.
* **`-cms 2048` is a lever for shallow transcripts, not the depth case.** The
  shipped `-cms 8192` already bounds a deep compaction to ~8k tokens of
  re-prefill; `-cms 2048` only helps when the transcript is short enough that
  8k spacing leaves no checkpoint between the last user message and the
  divergence — measured 3.4× at 6.6k depth, where the default gave nothing. It
  costs RAM (the `-ctxcp 32` cap fills sooner) and `serve.sh` does not set it;
  pass `-cms 2048` as an extra argument if the workload compacts shallow
  transcripts rather than deep ones.

## Reproducing

```
./scripts/build.sh                                     # once
export PATH=$PWD/tools/local/usr/bin:$PATH
export LD_LIBRARY_PATH=$PWD/build/bin:$PWD/tools/local/usr/lib/x86_64-linux-gnu
python3 scripts/wait_idle.py --system --idle-cores 3 --hold 30
./scripts/bench.py --stage ngl     --ngl-ladder 8,10 --depth 0 --reps 1 --lm dio --out results/dio9_ngl.jsonl
./scripts/bench.py --stage kv      --ngl 10 --depth 8192 --reps 1 --lm dio --out results/dio9_kv.jsonl
./scripts/bench.py --stage threads --ngl 10 --depth 0 --reps 1 --lm dio --out results/cl_threads.jsonl
./scripts/bench.py --stage depth   --ngl 10 --reps 1 --lm dio --out results/cl_depth.jsonl
./scripts/bench.py --stage batch   --ngl 10 --depth 4096 --reps 1 --lm dio --out results/dio9_batch.jsonl
./scripts/bench.py --stage load    --ngl 10 --depth 0 --reps 1 --lm dio --out results/cl_load.jsonl
./scripts/mtp_ab.py --ngl 8 --ctx 8192 --n-predict 64 --arms base,mtp-sidecar \
    --ngld 0 --reps 2 --server-extra "-lm dio -b 2048 -ub 512" --out results/final_mtp.jsonl

# MTP draft placement on the split: base vs CPU draft vs draft on the Vega.
# --server-extra is global to a run, so one -ts per invocation -- the CPU-draft
# rows in "MTP at the split" came from a -ts 4,1 run of the same harness.
./scripts/mtp_ab.py --ngl 28 --ctx 131072 --n-predict 64 \
    --arms base,mtp-sidecar,mtp-draftgpu --ngld 0 --ngld-gpu 99 --draft-dev Vulkan0 \
    --reps 2 --out results/opt_draftgpu.jsonl \
    --server-extra "-dev CUDA0,Vulkan0 -sm layer -ts 6,1 -np 1 -lm dio -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on"
# Fit anchors behind serve.sh's -ngl derivation (short prompt: cheap rungs)
./scripts/split_fit.py --ctx 8192   --ngl-ladder 34,36,38,40 --ts 6,1 --out results/split_fit.jsonl
./scripts/split_fit.py --ctx 32768  --ngl-ladder 32,34,36    --ts 6,1 --out results/split_fit.jsonl
./scripts/split_fit.py --ctx 131072 --ngl-ladder 28,30       --ts 6,1 --out results/split_fit.jsonl
# ...and the same at the shipped config with a realistic prompt (slow rungs)
./scripts/split_fit.py --ctx 131072 --ngl-ladder 28,30 --ts 6,1 \
    --prompt-chars 0 --n-predict 32 --out results/split_fit_long.jsonl
# --fit as the layer-budget source (--autofit omits -ngl/-ts; single rung), and
# the margin sweep behind the adaptivity table
./scripts/split_fit.py --autofit --ctx 131072 --prompt-chars 600 --out results/autofit.jsonl
for m in 3176 3688 3900 4176 5176; do
    ./scripts/split_fit.py --autofit --fitt 256,$m --ctx 131072 --prompt-chars 600 \
        --out results/autofit_sweep.jsonl
done
# prefill-side dead ends: batch threads, larger batches, smaller ubatch
./scripts/split_fit.py --ngl-ladder 28 --ts 6,1 --prompt-chars 0 --n-predict 32 \
    --out results/tb16_fit.jsonl \
    --server-extra "-lm dio -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on -tb 16"
./scripts/split_fit.py --ngl-ladder 28 --ts 6,1 --prompt-chars 0 --n-predict 32 \
    --out results/batch_hi_fit.jsonl \
    --server-extra "-lm dio -b 2048 -ub 1024 -ctk q4_0 -ctv q4_0 -fa on"
./scripts/split_fit.py --ngl-ladder 30,32,34 --ts 6,1 --out results/ub256_fit.jsonl \
    --server-extra "-lm dio -b 2048 -ub 256 -ctk q4_0 -ctv q4_0 -fa on"
# CPU affinity at the shipped config (un-pinned is the fastest of the three)
./scripts/split_fit.py --ngl-ladder 28 --ts 6,1 --prompt-chars 0 --n-predict 32 \
    --out results/cpu_pin_fit.jsonl \
    --server-extra "-lm dio -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on --cpu-strict 1 -Cr 0-15"
# speculation variants: --no-mtp + the spec flags in --server-extra
./scripts/split_fit.py --no-mtp --ngl-ladder 28 --ts 6,1 --prompt-chars 4500 --n-predict 64 \
    --out results/spec_ab.jsonl --server-extra "-lm dio -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -fa on \
    --spec-type draft-mtp,ngram-simple -md models/mtp-Qwen3.8-27B-Q4_0.gguf -devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0"
# agentic-coding profile: prefix reuse on growth, full re-prefill on a rewrite,
# and the per-slot context cost of extra slots (see "Agentic-coding profile")
./serve.sh &                       # then, against a running server:
P="$(head -c 4000 data/long_prompt.txt)"
curl -s localhost:8080/completion -H 'Content-Type: application/json' \
  -d "{\"prompt\":\"$P\",\"n_predict\":4,\"cache_prompt\":true}"      # read .timings.prompt_n
#   ...repeat with ~200 chars appended (prompt_n ≈ 200), with the same prompt
#   again (≈ 4), and with 2000 chars rewritten mid-prompt (prompt_n ≈ full).
./serve.sh &                       # /props -> n_ctx = 65536, total_slots = 2 (the default)
NP=1 ./serve.sh &                  # /props -> n_ctx = 131072, total_slots = 1
# ...and the pool cannot be grown instead: --ctx 262144 with --np 2 does not load
./scripts/split_fit.py --np 2 --ctx 262144 --ngl-ladder 28 --ts 6,1 --out results/np2_fit.jsonl
./scripts/split_fit.py --autofit --np 2 --ctx 131072 --prompt-chars 600 --out results/autofit_np2.jsonl
pi -p 'Reply with exactly: pong'   # the real client, against a running server
omp models --json                  # effective window per model (llama.cpp -> 59392)
omp -p 'Reply with exactly: pong' --model llama.cpp/Qwen3.8-27B --no-session
./scripts/quant_compare.sh                              # quant ceiling, speed, perplexity

# one model across both GPUs, remainder on CPU (see "Thunderbolt eGPU")
build/bin/llama-completion -m models/Qwen3.8-27B-UD-Q4_K_M.gguf \
    -dev CUDA0,Vulkan0 -sm layer -ts 4,1 -ngl 40 -lm dio \
    -ctk q4_0 -ctv q4_0 -fa on -no-cnv -t 8 -c 8192 \
    --seed 42 -f data/long_prompt.txt -n 32

# MTP draft chain (see "The draft chain"). One invocation per arm, because
# --server-extra is global to a run; alternate the arms by hand for reps.
# SP is data/long_prompt.txt (feature-list, 46/48 accepted) or its first 4500
# chars (mid-document, 32/90). Substitute "--spec-draft-n-max 3" for the
# upstream default and "--spec-draft-n-max 14" for the aggressive arm.
./scripts/mtp_ab.py --ngl 32 --ctx 32768 --threads 8 --arms base --n-predict 64 \
    --prompt-file "$SP" --out results/draft_chain_P1_nmax6p50_r1.jsonl \
    --server-extra "-dev CUDA0,Vulkan0 -sm layer -ts 6,1 -lm dio -b 2048 -ub 512 \
    -ctk q4_0 -ctv q4_0 -fa on --spec-type draft-mtp \
    -md models/mtp-Qwen3.8-27B-Q4_0.gguf -devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0 \
    --spec-draft-n-max 6 --spec-draft-p-min 0.5"

# n-gram speculation on the content it exists for: all of scripts/bench.py in the
# prompt with "return the complete file verbatim", whose output is the file.
python3 -c "open('/tmp/code_edit.txt','w').write('Here is the complete contents of a Python file from a project.\n\nChange the default \`--reps\` value from 1 to 2 and return the complete file, verbatim in every other respect. Output only the file, with no commentary, no markdown fences, and no summary.\n\n----- BEGIN bench.py -----\n' + open('scripts/bench.py').read() + '\n----- END bench.py -----\n')"
./scripts/mtp_ab.py --ngl 32 --ctx 32768 --threads 8 --arms base --n-predict 96 \
    --prompt-file /tmp/code_edit.txt --out results/ngram_code_C1_mtpngram_r1.jsonl \
    --server-extra "-dev CUDA0,Vulkan0 -sm layer -ts 6,1 -lm dio -b 2048 -ub 512 \
    -ctk q4_0 -ctv q4_0 -fa on --spec-type draft-mtp,ngram-simple \
    -md models/mtp-Qwen3.8-27B-Q4_0.gguf -devd Vulkan0 -ngld 99 -ctkd q4_0 -ctvd q4_0"
# ...and "--spec-type ngram-simple" alone, and the plain draft-mtp control.

# Context checkpoints / compaction (see "Context checkpoints need
# message_delimiters"). --mode raw is the probe that produced the old
# "compaction pays full price" conclusion; --mode chat sends the delimiters the
# differential autoparser sends for every /v1/chat/completions request.
./scripts/ckpt_probe.py --mode raw  --out results/ckpt_probe.jsonl
./scripts/ckpt_probe.py --mode chat --out results/ckpt_chat_probe.jsonl
# ...and the same at ~12.5k depth, where the shipped -cms 8192 spacing can show
# itself: --chunk 5200 --rewrite-turn 9
./scripts/ckpt_probe.py --mode chat --chunk 5200 --rewrite-turn 9 \
    --out results/ckpt_depth_probe.jsonl
```

`bench.py` does not export `PATH`/`LD_LIBRARY_PATH` itself — set them on the same
command line, or the child `llama-bench` cannot find `libllama.so`.
`--out` is appended to, and `.csv`/`.md` siblings are derived from it — use a
distinct `--out` per stage, and delete stale ones first. `--dry-run` prints the
argv it would run; it does not load a model, so it cannot show the baseline.
`--ngl-ladder` overrides the built-in `NGL_LADDER` for `--stage ngl` (the rung
wins over a base `--ngl`, which that stage ignores).

**Measure on an idle host.** `bench.py` settles VRAM before every arm and stage,
and `wait_idle.py --system` gates on total host CPU, but neither can fix a busy
machine. Results taken under load are recorded with their `bg_cpu_pct` so they
can be discarded.

# Second pass (see "A second pass: where the shipped step time actually goes"):
#   - CPU frequency: powerprofilesctl set performance|balanced, then run the
#     shipped config under scripts/freqwatch.py (CPU freq + package temp +
#     per-device clocks every 0.5 s) and compare gen-phase (last 15 s) t/s.
#   - Draft cost: `-lv 6` and grep the server log for
#     "statistics.*draft-mtp.*dur(" — the per-step draft ms.
#   - Draft variants: split_fit --draft models/... and --draft-dev CUDA0.
#     The Q2_K and Q4_0-output drafts were made with
#     llama-quantize --allow-requantize --output-tensor-type <q2_K|q4_0>.
#   - scripts/instrument_run.py <port> <out.jsonl> <pid> samples per-thread CPU,
#     GPU util (NVML, cheap) and freq during one live completion.

## A second pass: where the shipped step time actually goes **[clean]**

A follow-up sweep aimed the remaining levers at the shipped config and failed
to beat it; the value is in what the measurements rule out. All runs are the
shipped shape (`-c 131072 -ngl 26 -ts 6,1 -np 1`, MTP with the draft on the
Vega, `-lm dio`, `data/long_prompt.txt`, 64 tokens out), idle host.

### Generation is CPU-frequency-independent

`powerprofilesctl` (no root) switches the CPU's HWP EPP between
`balance_performance` and `performance`. Interleaved A/B at the shipped config,
generation-phase CPU frequency sampled at 2 Hz (`scripts/freqwatch.py`):

| EPP | gen-phase freq | generation t/s | `bg_cpu_pct` |
|---|---|---|---|
| `balance_performance` | 3640 MHz | **6.351** | 1.9 |
| `performance` | 4100 MHz | 6.282 | 7.0 |

**+12.6 % CPU frequency, flat throughput.** The 9900K is not clock-bound during
generation; the verify cost does not scale with the CPU's ALU rate. This also
rules out the obvious privileged lever — raising the 100 W RAPL PL1
(`constraint_0_power_limit_uw` reads 100 W against a 125 W PL2) — since a
higher PL1 would only buy the same +frequency that EPP already bought for
nothing. EPP=`performance` additionally holds all 16 threads at 4.8 GHz idle,
wasting power under the same 100 W cap; `balance_performance` is the correct
setting. The gen-phase average at balance is ~3.6 GHz, i.e. right at the 100 W
all-core AVX2 wall, package temp 60–80 °C — power-capped, not thermal.

### The step is draft-cheap and verify-heavy

llama.cpp's speculative driver logs per-impl `dur(begin, draft, accept)` at
trace level. At the shipped config (`-lv 6`, 8k-char mid-document prompt,
32 tokens out):

```
statistics draft-mtp: #calls(b,g,a) = 1 11 7, #gen tokens = 29, #acc tokens = 19,
dur(b,g,a) = 0.006, 300.642, 0.013 ms
```

The draft costs **27 ms per step** (10.4 ms per draft token), not the hundreds
of milliseconds the step budget implied. The remaining ~900 ms is the target
verification pass. Its cost scales with the verified batch (a batch-6 step costs
~2x a batch-1 step at the same context) but not with CPU frequency — which is
why neither clock nor thread tuning moves it, and why the batch-side levers in
"Prefill-side levers that are dead ends" also fail to.

### Draft-model levers tried and rejected

The draft's 248k×5120 `output.weight` is q3_K (521 MiB) and is read once per
draft token; at ~10 GB/s effective on the Vega it was the candidate bottleneck.
It is not — every way of shrinking or moving it lost:

| variant | generation t/s | draft accepted | why it lost |
|---|---|---|---|
| shipped (q3_K output, on the Vega) | **6.34** | 53/55 | — |
| Q2_K output + nextn (`--output-tensor-type q2_K`) | 4.12 | 48/61 | acceptance 96→79 % |
| Q4_0 output (`--output-tensor-type q4_0`) | 5.68 | — | +161 MiB of bytes, no acceptance gain |
| draft on the 1070 (`-devd CUDA0`), `-ngl 24` | — | — | does not load: MTP pp compute buffer |
| draft on the 1070, `-ngl 22` | 5.45 | — | 4 fewer trunk layers cost more than CUDA's batch-1 kernels gained |
| `-ngl 24 --spec-draft-n-max 10` (longer chain) | 5.93 | 57/56 | 2 lost layers > longer chain |
| `-ngl 24 --spec-draft-n-max 12` | — | — | health timeout at load |

The q3_K output with 96 % acceptance is the sweet spot: smaller quants break
acceptance (which costs real verify passes), bigger quants add bytes for
nothing, and the 1070 cannot hold the draft without giving up trunk layers it
needs more. The draft-chain-at-128k question from the earlier "Still open" is
now answered: at `-ngl 24` the longer chain drafted more per step (6.3 vs 5.0)
but the two lost layers dominate.

### Smaller trunk quants do not help generation at the split

The quant comparison above was measured on the Vega-only path, where offload
was capped at 12-20 layers. At the split, a smaller quant's smaller layers
should buy more offload — and they do, for prefill — but generation is
*slower*. Measured at the shipped shape with `UD-Q2_K_XL` (`-ngl` 34/38, MTP on
the Vega, 128k):

| trunk | `-ngl` | pp t/s | gen t/s | draft accepted |
|---|---|---|---|---|
| UD-Q4_K_M (shipped) | 26 | 33.63 | **6.38** | 53/55 |
| UD-Q2_K_XL | 34 | 54.55 | 4.39 | 52/57 |
| UD-Q2_K_XL | 38 | 59.31 | 4.96 | 52/57 |

Acceptance is unchanged (91 %), so this is a kernel-cost effect: the CPU's Q2_K
verify at batch 6 costs more per layer than the byte savings gain. Combined
with the frequency result above, the verify is bound by the CPU's per-layer
latency at the verified batch, which neither clock, quant, nor offload count
moves except through `-ngl` itself.

### `--poll` / threadpool spin **[clean]**

`--poll 100 --poll-batch 100 --spec-draft-poll 1` vs the default 50: 6.37 vs
6.34 t/s — +0.6 %, noise. The threadpool spin level is not a lever (the earlier
"Still open" entry is now closed).

### `-nkvo 1` (KV on CPU) is a wash at the depths that matter

The 16 KV layers sit at trunk layers 3, 7, …, 63 (every fourth), so of the 26
offloaded layers six hold KV (~880 MiB on the GPUs at 128k q4_0). `-nkvo 1`
moves those to host RAM and frees ~880 MiB — enough for ~3 more trunk layers —
but it also moves those six layers' attention to the CPU (with flash attention,
KV placement decides where the op runs). At depth 5.2k the freed layers win
(~3 %); at 64k+ the added CPU attention costs more than the weights saved. Not
a clean win at any depth the workload actually runs.

### The Vega is pinned at its base clock during inference

`pp_dpm_sclk` shows the Vega at **852 MHz (level 0) for the entire generation**
— it boosts (to 1145 MHz) only under sustained load, and every model workload
is bursty (draft decodes ~10 ms, its 3 trunk layers, the display).
`power_dpm_force_performance_level = high` is a privileged change; the draft is
only ~27 ms/step so the ceiling is small, but the Vega's own 3 trunk layers
would run ~1.9x faster.

### Net

The shipped configuration is the fastest measured on this host. The one large
lever remaining is offload itself (`-ngl`, gated by VRAM and the display cap),
which is already at its 128k ceiling; at a light desktop baseline
(≤ ~1540 MiB) `NGL=28` remains the +7 % opt-in.

## Still open

* **`-lm mlock`** — blocked on `RLIMIT_MEMLOCK` (8 MiB, needs a privileged
  change) and argued to be redundant against `-lm dio`.
* **The `-ngl` 0–6 rungs** were last measured under load; their VRAM figures are
  sound but their rates are not.
* **The `-ngl` 30 rung at 128k is verified only to depth 5246**, which is why
  `serve.sh` ships 28: the ceiling was set from probes that peak at 5246 tokens
  and the flash-attention workspace was assumed to grow with context. Depth
  added only +16 MiB to the 1070's peak at fixed `-ngl` (600-char vs 5246-token
  prompt), and the fit models the pp compute buffer at the full `n_ctx`, so the
  expectation is that 30 survives a real 130k prefill — unmeasured, and a
  73-minute run to settle. `FIT=1` picks 30 on a light desktop and takes that
  bet.
* **Row/tensor split would be the next structural lever** (both GPUs on every
  layer, including prefill), and is blocked on the backends, not on tuning: it
  needs a SYCL build. See "Split modes other than `-sm layer` are unavailable".
* **MTP at 130k depth.** The 6.22 t/s figure is at depth 5246; the 1.19 t/s
  end-to-end number is the base config at 130 729 tokens. The draft's benefit at
  full depth is unmeasured, and its acceptance rate is the thing that decides it
  — see "MTP's benefit is content-dependent".
* **The draft's own context length.** It is created at the target's `n_ctx`
  (131072) and needs a KV cache for it, ~134 MiB at q4_0. The MTP head only ever
  looks at the last few tokens, but there is no flag to shrink its window.
* **`-t` at other contexts.** Verified at the shipped 128k split (8 beats 12, 6
  and 4); the 32k/8k splits were not swept, though the CPU work there is
  smaller still.
* **`--spec-draft-n-max` above 14.** The marginal cost of a draft step (76 ms
  for ~0.96 accepted tokens) was still below the arm's running rate at 14, so
  the high-acceptance optimum has not been found — only bounded from below. At
  the shipped 128k context, `-n-max` above 6 is unaffordable on the 1070
  (`n_outputs_max` scales with the chain) and trading `-ngl` down to buy it back
  loses more than the longer chain gains — see "Draft-model levers tried and
  rejected".
* **A short n-gram draft.** `--spec-ngram-simple-size-m` defaults to 48 and it
  is the *length* of the drafts that made `ngram-simple` lose (8.6 accepted
  tokens per step at 1.9 s/step against MTP's 2.8 at 0.56 s). A much shorter
  `size_m` was not tried.
* **`-bs` (backend sampling).** `--poll` was swept (50 → 100, +0.6 % noise —
  see "A second pass"); backend sampling remains untested and experimental.
* **Compaction at 130k.** The checkpoint bound is measured at 6.6k and 12.2k
  depth; the 130k case follows from the `-cms` spacing rather than from depth,
  but a 73-minute prefill is what it would take to confirm.
* **A `--fit`-derived `-ngl` at the current desktop baseline.** With the desktop
  at ~1.8 GiB the shipped 128k/28 config peaks ~5.3 GiB and is killed by the
  watchdog; `FIT=1` would give up layers to hold the cap, and the resulting
  throughput on a *heavy* desktop has not been measured.

## AMD-only Vega optimization (Qwen3.5-4B)

The Vega-10-only default (Qwen3.5-4B, fully resident, no eGPU) was swept for
throughput. Measured with `scripts/bench.py --dev Vulkan0` (llama-bench, 3
reps, guarded), shallow and at depth 4096; quality by llama-perplexity on
`data/ppl_corpus.txt` (~180k tokens). Every number on this machine after a
reboot; the pre-reboot live reading of ~29 t/s was contaminated (loaded
desktop, cold shader cache) and is superseded.

| quant | gen t/s shallow | gen t/s d4096 | pp512 t/s | PPL (180k tok) | client MiB |
|---|---|---|---|---|---|
| Q4_K_M | 50.8 | 49.1 | 508 | 8.4735 ± 0.067 | 3208 |
| **Q4_K_S** | **55.0** | **50.4** | **531** | **8.5360 ± 0.068** | 3064 |
| IQ4_XS | 55.9 | 50.6 | 564 | 8.6345 ± 0.069 | 2956 |
| Q4_0 | 56.1 | 52.3 | 577 | 8.7235 ± 0.070 | 3057 |
| Q3_K_M | 48.4 | 45.0 | 494 | — | 2781 |
| Q5_K_M | 46.7 | 40.9 | 509 | — | 3592 |

**Winner: Q4_K_S** — +2.6 % generation and +4-5 % prompt over Q4_K_M at
statistically identical perplexity (8.54 vs 8.47, within 1σ), ~140 MiB lighter
under the cap. Q4_0 is fastest (+6.5 %) but measurably worse quality (8.72,
~3.6σ); IQ4_XS splits the difference on speed but still loses quality (8.63,
~2.3σ). **Q3_K_M is slower than Q4_K_M despite being smaller** — its heavier
K-quant kernels cost more than the byte savings on this GCN (no int-dot, no
tensor cores) — same shape as the 27B finding.

The remaining knobs are settled, not swept further:
- **Threads: a wash** — 48.1-48.6 t/s generation across `-t` 4-16 (prompt
  426-428). Ship `-t 8`.
- **Batch: keep 2048/512** — b512/ub128 gains +4 % generation (48.2 → 50.1)
  but loses −12 % prompt (429 → 379); agent transcripts re-prefill often, so
  prompt wins. Smaller batches do buy VRAM (3064 → 2683 MiB at b512) if the
  cap is ever tight.

Shipped live at 64k: **~19 t/s generation on short prompts** (a full 64k-deep
session runs ~16), 4465-4477 MiB of the Vega under the 5000 cap, valid
OpenAI-format tool calls. A one-off post-reboot reading of ~53 t/s at 64k
could not be reproduced — the shipped server rate is ~19, and the *allocated*
context is a first-order lever: measured server t/s at short prompt was ~35 at
a 32k pool, ~26 at 48k, ~19 at 64k. The 9B's Q4_K_M on the eGPU was not
re-swept (the eGPU is powered off).

**Operational lesson: never let a benchmark be force-killed mid-GPU-operation.**
Two `llama-bench` runs SIGKILLed by a command deadline wedged the AMDGPU/TTM
path (`uvm_va_space_destroy`, D-state, uncancellable) and the GPU needed a
reboot. `scripts/bench.py` runs its arms under `scripts/guard.py` (clean child
cleanup) — use it, and give it generous deadlines.

## Inkling 2 Mini IQ4_NL **[clean]**

Switched the serving default to [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(Thinking Machines Lab, 2026-11-20): a **looped MoE** — 24 physical decoder
layers, the middle 12 run 3× per token (48 visits), 128 routed experts with
8 active per visit, expert intermediate 1152, hidden 2304, ~26B physical /
~3B active parameters. Five of six layers are sliding-window (1024) with one
full-attention layer, so KV is small (q4_0: ~344 MiB at a 32k pool). Runtime
upgraded `dd099a6` → `46eb174` for the `inkling2_loop` arch (#32694); the
GGUF is the official ggml-org IQ4_NL (17.6 GB — experts of layers 0–19
IQ4_NL, all else Q8_0; experts 14.7 GiB, non-expert 1.69 GiB of the file).
Served with `-cmoe` (experts as mmap pages in RAM) + `--jinja` (the chat
template carries `reasoning_effort`; the legacy template path does not know
this arch). No DSpark speculation (#32218 open in mainline). One ~901-token
prompt, 128 generated tokens, one rep per arm, desktop light (~1.1 GiB of
the Vega), no `guard.py` in the loop; VRAM/GTT sampled at 0.5 s
(`scripts/bench_inkling.sh`, raw rows in `results/inkling_ub_cache*.jsonl`):

| arm | prompt t/s | gen t/s | peak system VRAM | peak GTT |
|---|---:|---:|---:|---:|
| `-ngl 99 -cmoe` cache 0, ub 256 | 39.90 | 6.13 | 7513 MiB | 5267 MiB |
| `-ngl 99 -cmoe` cache 0, ub 128 | 30.32 | 6.46 | 7867 MiB | 6085 MiB |
| `-ngl 99 -cmoe` cache 0, ub 64 | 18.30 | 6.23 | 8135 MiB | 5977 MiB |
| `-ngl 99 -cmoe` cache 1024, ub 256 | 38.42 | 2.16 | — | — |
| `-ngl 99 -cmoe` cache 1024, ub 128 | 28.67 | 2.13 | — | — |
| `-ngl 99 -cmoe` cache 1024, ub 64 | 16.61 | 2.13 | — | — |
| `-ngl 99 -cmoe` cache 1024, ub 32 | 9.06 | 2.13 | — | — |
| cache 1024 + `-lm none` (pinned), ub 128 | 28.24 | 2.13 | 7972 MiB | 6085 MiB |
| cache 1024 + `-lm none` (pinned), ub 64 | 17.52 | 2.23 | 7489 MiB | 5077 MiB |
| cache 1024 + `-lm none` + `--moe-cache-cpu-share 1.0`, ub 128 | 28.24 | 2.12 | 7972 MiB | 5174 MiB |
| `-ngl 0 -dev Vulkan0` (all weights CPU), ub 128 | 25.85 | 5.61 | ~7300 MiB | ~6000 MiB |
| `-dev none` (pure CPU), ub 128 | 24.77 | 5.62 | 1194 MiB (desktop only) | — |
| `-dev none` (pure CPU), ub 512 | 23.84 | 5.64 | 1194 MiB (desktop only) | — |

Conclusions:

* **The looped graph does not fit the Vega under the cap** (superseded: it
  does with `--no-op-offload`, see "dense weights on the Vega" below). The ops the
  scheduler assigns to the GPU reserve a **7–8 GiB Vulkan0 compute buffer**:
  11.2 GiB at `-ub 512`, ~6.6 GiB at `-ub 32`, nearly independent of context
  (6.64 GiB at ctx 2048 vs 7.62 at 32768) and unchanged by `-fa off`. The
  same graph scheduled entirely on the CPU needs **839 MiB**
  (`-dev none`, CPU compute buffer). RADV spills the excess into GTT
  (5–6 GiB observed), so `-ngl 99` runs but peaks at 7.3–8.1 GiB of system
  VRAM — every Vulkan-in-schedule config breaches the 5500 MiB cap and
  `guard.py` kills it at load (observed: killed at 7284.6 MiB on the first
  `./serve.sh` attempt). Pure CPU is the only guard-safe Vega-only rung and
  gives up almost nothing: 5.62 vs 6.13–6.46 t/s generation.
* **The MoE expert cache loses on this host, decisively** — 3× generation
  (2.13 vs 6.13–6.46 t/s), unchanged by pinning the host experts (`-lm
  none`) or by `--moe-cache-cpu-share 1.0`. The upload path is not the
  bottleneck: the Vega's own expert-matmul throughput is below the 8-thread
  CPU's, so computing cache hits on the GPU costs more than the saved
  uploads win. Same conclusion as the Swift spill path above. Shipped as
  `MOE_CACHE_MIB` defaulting to 0 (eGPU rung only).
* **Generation on the CPU rung is RAM-bandwidth-bound**: ~1.7 GB of expert
  weights touched per token at 5.6 t/s ≈ 9.5 GB/s (corrected below: this
  counts experts only; with the dense weights it is ~22–25 GB/s). Ubatch is irrelevant
  (prompt 24.8 at ub 128 vs 23.8 at 512; gen flat).
* **eGPU rung unmeasured** (`-dev CUDA0 -ngl 99 -cmoe`): the Vulkan
  reservation analysis does not transfer to CUDA, but 7–8 GiB compute
  buffer + 1.26 GiB non-expert weights + KV sits at or over the 1070's
  8192 MiB — verify on first attach, drop to `NGL=0` if the load OOMs.
* Guarded end-to-end check of the shipped default (`./serve.sh`, `-dev
  none`): loads clean under `guard.py`, 1194 MiB system VRAM (desktop
  only), correct completion with `reasoning_effort` honored. The server-side
  default effort is shipped as `low` (`EFFORT=` env, `--reasoning-effort`):
  the template's own default `high` made short `max_tokens` budgets end
  entirely inside thinking and return empty content (observed: 120 tokens,
  empty content). With the `low` default and no client effort, the same
  prompt returns content with a short (~336-char) thinking trace.

### Inkling 2 Mini: parallelism (team serving) **[clean]**

How much concurrency the pure-CPU Inkling path supports, and what it costs.
Workload per arm: N = np concurrent `/completion` requests, each a DISTINCT
~900-token prompt (different corpus regions, so expert routing differs
across streams — identical prompts would share expert reads and flatter
parallelism), 256 generated tokens, greedy. Server pinned to CPUs 8-15
(one SMT lane per physical core) via `taskset`; desktop load left running
deliberately (this is a shared workstation — the numbers are the ones a
team actually gets). Desktop load varied between arms (loadavg 11-33), so
the np1/np2/np4 arms were run TWICE in interleaved order (np1, np2, np4,
np1, np2, np4) to cancel the drift; raw rows in
`results/inkling_np.jsonl`, driver `scripts/bench_inkling_np.py`. An
earlier uncontrolled single pass is kept as
`results/inkling_np_uncontrolled.jsonl` — its np2@c32k arm (0.41 t/s per
stream) and np2@c64k arm (3.5 t/s per stream) differ only in context and
differ 8x in speed: a pure load-drift artefact, and the reason for the
interleaving.

| arm (t8, pinned) | loadavg range | agg gen t/s | per-stream gen t/s | agg prompt t/s |
|---|---|---:|---|---:|
| np1, rep 0/1 | 12-18 | 2.08 / 2.08 | 3.39 / 3.38 | 8.6 |
| np2, rep 0/1 | 11-20 | 2.14 / 2.14 | 2.13-2.65 | 8.6 |
| np4, rep 0 | 14-19 | 2.41 | ~1.35 | 9.5 |
| np4, rep 1 | 14-26 | 1.37 | ~0.88 | 5.4 |
| np1, t16 | 19-24 | 1.25 | 2.06 | 5.2 |
| np2, t16, 64k pool | 21-33 | 1.54 | 1.56 | 6.2 |

Conclusions:

* **Aggregate token throughput is FLAT in `-np`.** 2.08 → 2.14 → 2.41 t/s
  across np 1/2/4 (rep 0). The CPU decode path saturates at ~2.1-2.4 t/s
  total under real desktop load; slots split that total, they do not
  multiply it. This is a different regime from the 27B Vega-only path,
  where a second slot bought ×1.4-1.5 total — there the bottleneck was
  per-stream serial CPU; here the expert matmuls already saturate the
  cores/RAM at one stream.
* **So slots buy concurrency, not speed.** np2: two agents progress at
  ~2.1-2.7 t/s each (−25 % vs solo 3.4) instead of one waiting for the
  other. np4: four agents at ~1.35 t/s (−60 %) for +16 % total at best —
  and rep 1 collapsed to 1.37 total when the desktop load spiked to 26,
  so np4 is fragile on this box.
* **16 threads is worse** (1.25 vs 2.08 agg at np1) — consistent with the
  27B finding — with the caveat that the t16 arms ran pinned to 8 CPUs
  (2 threads per CPU). Not re-swept unpinned; t8 stays the default.
* **The 64k pool costs nothing measurable** (KV for this model is tiny:
  SWA 1024 on 40 of 48 visits; ~0.7 GiB at a 64k pool) and keeps a full
  32k slot per agent at np2. Its throughput rep came from the uncontrolled
  pass only (2.52 agg, 3.5 per stream — the best np2 numbers), so treat
  "no penalty" as likely rather than proven.
* **Pin: closed — no effect.** Interleaved A/B (np1/np2 × pin/nopin × 2
  reps, `results/inkling_np.jsonl` labels `np1_pin`…`np2_nopin`), desktop
  load settled to loadavg 7-9 for all but the first two arms: aggregate
  generation pin 2.26/2.73 (np1) and 3.12/3.17 (np2) vs unpinned
  2.29/2.76 and 3.17/3.07 — even within ~1 %. `taskset -c 8-15` (one SMT
  lane per physical core) neither protects the server from the desktop
  nor costs it anything; serve.sh ships unpinned. (The first single-pass
  pin attempt was voided by a load spike — nopin arms at loadavg 39-45 vs
  11-20 pinned — and is superseded by this run. A leaked bench server
  from that attempt, 17 GiB of mmap + 225 % CPU, was itself part of that
  spike; the driver now kills any stale server on its port and terminates
  the child on health-timeout.)
* **Load level moves the absolute numbers a lot.** This A/B ran at
  loadavg ~8 (vs 11-20 for the np sweep above) and measured solo
  5.3-5.5 t/s and np2 aggregate 3.07-3.17 t/s — the best numbers yet.
  At this lighter load np2 beats solo by ~15 % aggregate (3.1 vs 2.7),
  so "flat in -np" (measured at loadavg 11-20) softens to: np2 is equal
  to +15 % over solo depending on desktop load; np4 still splits the
  same total four ways. The shipped np2 default is right under both
  load regimes.
* **Shipped team default: `-np 2`, 64k pool (32k per slot).** More than 2
  agents queue for slots; llama.cpp's prompt cache makes a queued agent's
  resume cheap (~5 s vs a full re-prefill, per the 27B measurements).
* The real lever for more total throughput is not `-np` — it is moving the
  expert matmuls off the CPU (the unmeasured eGPU rung) or a faster host.

### Inkling 2 Mini: threads (t8/t12/t16) **[clean]**

Closes the threads question on the shipped team config (np2, 64k pool,
unpinned — pinning measured no effect). Interleaved t8/t12/t16, two reps
each, same driver and workload as the parallelism study
(`results/inkling_np.jsonl`, labels `np2_t{8,12,16}_c64k`); desktop load
loadavg 8-18 across arms:

| arm | loadavg range | agg gen t/s | per-stream gen t/s | agg prompt t/s |
|---|---|---:|---|---:|
| t8 | 9-15 | 3.17 / 2.58 | 2.82-3.64 | 10.4-12.8 |
| t12 | 8-16 | 3.04 / 2.62 | 2.90-3.56 | 10.5-12.2 |
| t16 | 11-18 | 3.27 / **1.12** | 0.90-3.58 | 4.5-13.2 |
| t16 pinned (16 thr on 8 CPUs) | ~10 | 2.16 | 2.21 | 8.7 |

Conclusions:

* **t8 and t12 are equivalent** (within noise in both reps, both axes) —
  same as the 27B finding ("4-12 are equivalent").
* **t16 is a lottery.** Best case +3 % over t8 (3.27 vs 3.17); worst case
  −65 % (1.12) when the desktop load rises mid-run. More threads claim
  more of the box and lose more when the desktop spikes — the same
  fragility np4 showed. The pinned t16 arm (2 threads per CPU) confirms
  the oversubscription penalty (2.16 vs 3.17 unpinned at comparable
  load).
* **Shipped: `THREADS=8` unchanged** — equal average throughput to t12,
  half the desktop contention of t16, one thread per physical core, and
  consistent with the 27B history. `THREADS=` remains an env override.

### Inkling 2 Mini: dense weights on the Vega **[clean]**

Measured 2026-11-23/24 on the pinned `46eb174` unless noted: `-dev Vulkan0
-ngl 99 --no-op-offload`, t8, q4_0 KV, 966-token prompt, 128 generated
tokens, two interleaved reps, under `guard.py` at the stated cap on total
system VRAM (desktop ~1.0-1.2 GiB). Driver `scripts/bench_inkling_vega.py`;
rows `results/inkling_vega_4g.jsonl`, `_np2.jsonl`, `_5g.jsonl` (the last on
draft PR #32898, whose CPU speed matches the pin). The np2 rows are two
concurrent requests on a 64k pool.

| arm | cap | prompt t/s | gen t/s | np2 gen per stream | np2 wall | peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| np1 pure CPU | 5000 | 22.4 (rep 2; rep 1 cold, 14.4) | 5.46 | | | 1041 |
| np1 dense, ub 128 | 4000 | 29.5 | 6.22 | | | 3505 |
| np1 + 1 looped layer's experts, ub 64 | 4000 | 28.4 | 6.20 | | | 3620 |
| np1 + 2 looped layers, ub 64 | 5000 | 30.3 | 6.49 | | | 4167 |
| np2 pure CPU | 5000 | 22.4 (rep 2; rep 1 19.2) | 5.38 | 3.65 | 127 s | 1337 |
| np2 dense, ub 64 | 4000 | 26.8 | 6.07 | 4.02 | 111 s | 3540 |
| np2 + 1 looped layer, ub 64 | 4000 | killed at load, 2/2 | | | | 4085 |
| np2 + 1 looped layer, ub 32 | 4000 | killed 1/2; other rep 25.4 | 6.20 | 4.12 | 115 s | 3873 |
| np2 + 2 looped layers, ub 64 | 5000 | 30.1 | 6.35 | 4.29 | 100 s | 4634 |

* **`--no-op-offload` removes the 7-8 GiB Vulkan buffer.** The likely cause
  is the scheduler reserving GPU copies of the looped layers' experts (12 ×
  546 MiB ≈ 6.4 GiB, matching the ubatch-independent floor); the flag's
  effect is measured, that mechanism is inferred.
* **Shipped then: dense only, one 64k slot (`-np 1`, 64k per agent
  required); superseded by the looped-layer ladder in "Vega clocks" below.**
  At np2/64k dense-only is ~10 % slower in np2 wall time than two looped
  layers but leaves ~1960 MiB under the 5500 cap instead of ~870.
  `serve.sh` runs pure CPU instead when `VRAM used + footprint + 600 > CAP` at
  launch (footprint computed from NP, CTX and UBATCH), or with `NGL=0`.
  Growth after launch is still guard.py's job.
* **The compute buffer scales with slot size × ubatch**, so `-ub 64` ships at
  every NP. `llama-fit-params` estimates (MiB; within 6 of the measured
  np1/32k/ub64, np2/64k/ub64 and np1/64k/ub64 runs): np1/64k ub32 2319, ub64
  2735, ub128 3602; np2/128k (64k per slot) ub16 2747, ub32 2955, ub64 3371.
  The np1 rows above used a 32k pool.
* **64k single slot** (`results/inkling_vega_64k.jsonl`, pin, cap 5500).
  Background load varied, so every rep is listed, prompt / gen t/s: pure CPU
  9.06/2.54, 21.2/5.31, 14.28/5.22; dense ub 64 (shipped) 25.7/6.00,
  13.29/2.61, 15.93/5.92; dense ub 32 15.84/6.02, 23.7/6.05. Best reps:
  generation 6.0 vs 5.3; prompt 25.7 (ub 64), 23.7 (ub 32), 21.2 (CPU). The
  model held 2740.7 MiB (ub 64) and 2324.3 (ub 32); system VRAM peaked as
  high as 5176 MiB as the desktop moved.
* **A per-op profile of CPU generation** puts ~88 % in matmuls: ~75 ms/token
  dense `MUL_MAT`, ~62 ms expert `MUL_MAT_ID`. Counting both, traffic is
  ~22-25 GB/s of a measured 36 GB/s read bandwidth. `-cmoe` versus repacked
  experts, OpenMP versus ggml's threadpool, and llama.cpp master versus the
  pin all measured the same on CPU.
* **Strata 0.1.66 (`strata-inkling`, CPU backend, same GGUF) is slower:**
  2.1 t/s generation, 10.1 prompt (one run, 64 in / 16 out). It has no Vulkan
  backend for this; its CUDA 12 engine lists the GTX 10 series as
  experimental, so it is worth a retest on the eGPU.
* Not measured: perplexity on the Vega path. Vision works (one image, encoder
  on the CPU). Two concurrent
  ~10k-token prompts through `serve.sh` completed with the model's own VRAM
  flat at 2396.7 MiB (no growth with depth to that point); prompt speed held
  25.3 t/s at 8k on the first slot alone. Later figures in that run are not
  usable: unrelated jobs raised loadavg to 34-43. The desktop also grew ~2 GB
  meanwhile and system VRAM peaked at 5423 MiB, 77 under the cap, so the
  launch-time check does not protect against later desktop growth.

### Inkling 2 Mini: DSpark speculation **[contended]**

Measured 2026-11-24, not wired into `serve.sh`. Drafter: the official
`mtp.safetensors`, converted with draft PR #32218 (`9f57b445`,
`convert_hf_to_gguf.py --dspark`; only `unembed` and `embed_norm` were
fetched from the 19.5 GB target) and quantized to Q8_0 (404 MB) and Q4_0
(220 MB). Same build with and without the drafter, one 64k slot, ub 64, cap
5500, temperature 0, 160 tokens, server restarted per sample. Driver
`scripts/bench_inkling_dspark.py` (as run; its paths point at the deleted
`third_party/dspark`), rows `results/inkling_dspark_paired.jsonl`. An earlier
block-ordered attempt is `results/inkling_dspark_contended.jsonl`. Another
job was loading the CPU and GPU, so each row carries the CPU cores other
processes used (in brackets). The second round was stopped part way.

| task | CPU Q8 drafter, n-max 3, gen t/s | no drafter, gen t/s | accepted / drafted |
|---|---|---|---|
| explain | 4.94 (0.3) | 6.05 (0.3) | 75 / 246 |
| code | 3.65 (7.0), 6.97 (2.5) | 3.35 (5.5), 2.19 (7.6) | 100 / 177 |
| edit | 6.27 (2.3), 6.85 (4.4) | 5.55 (4.7), 4.19 (5.1) | 101 / 174 |

* **Explain is the only clean pair: -18 %** (n-max 2: 5.07). Code and edit
  are probably faster but have no clean pair; the acceptance seen and a step
  of ~395 ms against ~165 ms per plain token predict ~7 t/s, not 8.
* **VRAM:** system peaks were 5429-5558 MiB with the drafter on the CPU and
  5121-5264 without. The arm labelled `q8n2gpu` (actually the **Q4_0**
  drafter on the Vega) failed 5/5. Three CPU-drafter runs also lost the
  server, one at a sampled peak of 4930; causes not confirmed.
* Output diverged from the control at temperature 0 in most runs, as early as
  character 35; not verified to be benign.
* Also tried at 64k (`results/inkling_vega_t8.jsonl`, rep 1 only): two and
  three looped layers' experts on the Vega were killed at the cap. The newer
  tree without a drafter measured 6.08 gen / 24.7 prompt, same as the pin.

### Inkling 2 Mini: Vega clocks **[clean]**

Measured 2026-11-24 on the pin, one 64k slot, t8, q4_0 KV, cap 5500, other
jobs paused (foreign CPU <= 0.35 cores in every row), desktop 1128-1247 MiB.
Prompt: 4000 characters of `data/ppl_corpus.txt` (966 tokens); generation:
128 tokens from "Once upon a time", temperature 0. Driver
`scripts/probe_vega_clocks.py`, rows `results/inkling_vega_clocks*.jsonl`,
GPU temperature and CPU clocks in the `.temps` files.

**At the default `auto` DPM the Vega never leaves its lowest clocks** while
generating: `pp_dpm_sclk` averaged 852-864 MHz (max 1200) and
`pp_dpm_mclk` 168-280 MHz (max 786). The work comes in short bursts between
CPU expert matmuls, so the governor never ramps. Forcing
`power_dpm_force_performance_level` to `high` (root, resets at boot) holds
1200 / 786:

| layers : ubatch (looped layers' experts on the Vega) | runs | gen t/s | prompt t/s | peak system VRAM |
|---|---:|---|---|---:|
| `auto` DPM, 0 : 64 (quietest runs, foreign 0.3-0.8) | 2 | 6.10, 6.09 | 25.4, 26.4 | 4262-5141 |
| `high`, 0 : 64 | 7 | 7.50-7.75 | 28.2-29.8 | 3868-3987 |
| `high`, 0 : 64, `--poll 100` | 3 | 7.59-7.69 | 28.4-29.0 | 3868 |
| `high`, 0 : 96 | 2 | 7.57, 7.51 | 29.4, 29.5 | 4429 |
| `high`, 1 : 64 | 2 | 7.70, 7.82 | 29.9, 29.8 | 4534 |
| `high`, 1 : 128 | 2 | 7.81, 7.83 | 32.1, 32.1 | 5402 |
| `high`, **2 : 32** | 2 | 8.01, 7.97 | 28.7, 28.4 | 4665 |
| `high`, **2 : 64** | 4 | 7.92-8.02 | 31.6-31.8 | 5081 |
| `high`, 2 : 96 | 2 | killed at the cap, 2/2 | | 5519 |
| `high`, 3 : 32 | 2 | 8.25, 8.24 | 30.3, 30.3 | 5212 |

* **Forced clocks: +25 % generation** (6.1 -> 7.6) at the same config. The
  `auto` rows were not fully quiet and have no same-session control, so the
  size of the gain is approximate; its direction is not in doubt.
* **Looped layers add ~5 % (two) to ~9 % (three)** at high clocks. Each
  layer's experts cost 547 MiB. Before the clock change they were tested
  only at 32k slots (6.49 vs 6.22); at 64k with a 1.6 GiB desktop they did
  not fit (`results/inkling_vega_t8.jsonl`).
* **Heat:** GPU peaked at 57 C. CPU clocks averaged 3.2-3.6 GHz with
  13-23 % of 2 s samples averaging under 1.5 GHz, which includes idle gaps
  between runs; a sustained (20-30 min) run is not measured.
* **Shipped:** `serve.sh` takes the first rung of `LOOP_LADDER`
  (`2:64 2:32 1:64 0:64 0:32`) whose footprint (the formula above
  + 547 per layer; 2:32 -> 3451, measured 3418) fits with the 600 MiB
  reserve, else pure CPU. At the measured 1128 MiB desktop that is 2:32:
  checked through `./serve.sh`, 8.5 t/s on 128 tokens from a 4-token prompt,
  4544 MiB system VRAM. 2:64 needs a desktop under ~1030 MiB. 3:32 is left
  out (288 MiB under the cap at a 1247 desktop). `LOOP_LAYERS=` /
  `UBATCH=` pin a rung; `serve.sh` prints a note when DPM is not `high`.
* The first `loop1`/`loop2` rows in `_high2.jsonl` are marked `invalid`:
  `-ot` came after `-cmoe` (the first matching override wins), so they ran
  the plain config.

## ErisInky: not runnable here; what to steal **[note]**

[Eriskii/erisinky](https://github.com/Eriskii/erisinky) is a from-scratch
Rust + Metal 4 inference engine for Inkling 2 Mini — **macOS on Apple
silicon only** (M5 neural accelerators for prefill GEMMs/attention; every
compute kernel is hand-fused `.metal`, no CPU fallback). This iMac
(Intel i9-9900K + Vega, Linux) cannot run it; not built, not attempted.
Recorded so the ideas are not lost:

* **The idea worth stealing: pre-computed KV for repeated context.** Their
  `inkling-ikv` harness compiles workspace files into content-hashed KV
  cartridges offline (or on GPU idle) and stitches them into live context
  at any offset — Inkling 2 Mini has **no RoPE** on its 8 global
  full-attention layers and a 1,024-token sliding window on the other 40,
  so pre-computed KV needs zero re-rotation. Measured 14–99× faster file
  ingestion than raw prefill. Our analog bottleneck is the same one: fresh
  agent-scaffold prefill (~4k tokens) and whole-file reads. llama.cpp's
  existing lever is `-ctxcp` (context checkpoints, already used on the
  Swift path) plus the server prompt cache for *repeated* prefixes; a
  true arbitrary-offset KV cartridge would need upstream work (llama.cpp
  issue, not a config change).
* **Decision-matrix lens:** their dense-vs-sparse crossover sits at
  ~70–100K tokens of context (below that, raw prefill wins; above,
  pre-computed/sparse KV wins). For us: prompt-cache resume vs full
  re-prefill — the shipped 64k slot is comfortably below any crossover,
  so plain prefill + prompt cache remains right unless team contexts
  grow past ~64k.
* **Corroborations from their measurements:** greedy decoding (`--temp 0`)
  was *worse* for agent loops (+110 s wall, repeated slice loops) —
  consistent with Inkling's recommended temp 1.0 / top-p 0.95 / top-k 64
  serving sampling; our temp-0 benchmark requests are measurement
  determinism only, not a serving recommendation. And their llama.cpp
  reference (32.7 tok/s decode on an M5 Pro) is a useful calibration
  point for what this architecture does on real GPU silicon.
* **Revisit triggers:** (a) an Apple-silicon Mac joins the fleet —
  ErisInky + `inkling-ikv` would then be the strongest Inkling serving
  stack measured anywhere (63 tok/s decode, 2,200 tok/s prefill,
  1M–10M context at single-digit GiB); (b) team contexts grow past
  ~64k tokens — then the cartridge/paging idea starts paying on this
  box too, via llama.cpp upstream; (c) llama.cpp grows a
  pre-computed-KV or persistent-cross-session prompt-cache story.

## Inkling 2 Mini: prompt cache — what reuses and what never does **[clean]**

The ErisInky follow-up: can llama.cpp's prompt-cache machinery give us
their pre-computed-KV wins (cheap file ingestion, cheap agent switches)?
Measured on the shipped Vega path (dense weights, `-cmoe`, mmproj loaded,
`--jinja`), one ~4.7k-token prompt family (scaffold + file + question;
driver `scripts/bench_inkling_cache.py`, raw rows in
`results/inkling_cache.jsonl`, probes in this narrative):

| probe | shape | prompt tokens processed | wall |
|---|---|---:|---:|
| cold (every arm) | scaffold+fileA, first hit | 4719 | ~255 s (18.5-18.8 t/s) |
| identical repeat, immediate | exact | **4** | **0.35 s** |
| **append-only** (+11 tokens) | agent-traffic shape | **11** | **~1 s** |
| diverge at 75 % (fileB vs fileA) | shared scaffold prefix | 4708 | ~255 s — full re-prefill |
| diverge mid-context (fileB first) | shared scaffold in the MIDDLE | 4708 | ~255 s |
| … mid-context, no mmproj + `--cache-reuse 32` | cartridge analog | 4708 | ~259 s |
| … diverge at 75 %, `--swa-full` | full-size SWA cache | 4708 | ~280 s |
| np2, two agents interleaved, default `-sps 0.1` | team shape | 4708-4731 every turn | ~255 s every turn |
| np2, `-sps 0.95`, two agents interleaved | team shape | **9-11** after warm | **~1 s** |

Findings:

* **Exact-continuation reuse works and is dramatic**: an append-only turn
  (how pi/omp actually talk — full history resent, growing at the tail)
  processes 9-11 tokens instead of 4719. The ~255 s scaffold prefill is
  paid once per fresh slot; every subsequent turn is ~1 s of prefill.
* **Partial reuse is structurally broken on `inkling2_loop` in this
  build.** The slot selector *finds* the shared prefix (logs
  `f_sim_best = 0.796, f_keep = 0.790`) and then processes the whole
  prompt anyway. Unchanged by: `--cache-reuse` (force-disabled under
  mmproj — `cache_reuse is not supported by multimodal`), dropping the
  mmproj, or `--swa-full`. Only f_keep ≈ 1.0 (the new prompt extends the
  cached sequence without diverging) reuses. The `.ikv` cartridge analog
  (mid-context KV stitching) has no working llama.cpp equivalent here;
  that needs upstream work.
* **The default slot selector makes it worse.** It prefers the
  highest-LCP slot over an empty one (0.79 beats empty), so a second
  agent's first request evicts the first agent's warm cache — and with
  partial reuse broken, every worker switch re-prefills everything. On
  np2 with default `-sps 0.1`, two interleaved agents re-prefilled
  ~4.7k tokens on EVERY turn (probe: all five turns 4708-4731 tokens).
* **The fix is one flag: `-sps 0.95`.** The selector then refuses
  broken partial matches; divergent requests fall through to an empty
  slot (LRU), each agent keeps a warm slot, and append-only turns hit
  f_keep ≈ 1.0: measured 11 / 11 / 9 tokens on the three follow-up
  turns. Trade-off: a NEW conversation sharing the scaffold pays a cold
  prefill instead of a (broken, equally expensive) partial reuse — and
  no longer evicts anyone's warm slot.
* **Shipped**: `-sps 0.95` (`SPS=` env) and **two 64k slots**
  (`CTX=131072 NP=2`) — 64k per agent is a hard requirement (README
  "Inkling 2 Mini"), and with the threshold each of the two slots stays
  warm for its own agent: verified live under guard (~3410 MiB Vega +
  946 desktop ≈ 4356, inside the 5500 cap; append-only turn on a 64k
  slot: 11 tokens / 0.9 s). Caveat: at the HEAVY desktop baseline
  (~2188 MiB) the total breaches the cap and guard.py kills the server —
  `CTX=65536 NP=1` (~2741 MiB) is the gaming-proof rung. Without the
  threshold, even the np2 shape re-prefilled ~4.7k tokens on every turn
  (measured).
* Operational guidance for clients: keep conversations append-only
  (pi/omp already do); do not interleave unrelated prompts into one
  conversation; a fresh session's first turn pays the full scaffold
  prefill once.

## Inkling 2 Mini: Vulkan shader fusions on the Vega **[clean]**

[alphawavesolutions-io/inkling2-vulkan-opt](https://github.com/alphawavesolutions-io/inkling2-vulkan-opt)
(MIT) patches llama.cpp `b12628` with 10 fused Vulkan shaders for the
Inkling-specific ops (SSM_CONV_DECODE, DEPTH_MIX, CONTROL_DOWN/UP,
REL_BIAS_MASK, SITU, TOPK_MOE, L2_CLIP, SIGMOID_MUL): GPU dispatches per
token 7,145 → 1,881. Upstream measured +26–33% decode on RDNA 3.5
(gfx1151); the question was whether it transfers to this box's GCN5 Vega
(gfx900) with experts on CPU (`-cmoe`), where decode is expert-bound.

Paired A/B, identical flags (the shipped config: `-ngl 99 -cmoe
--no-op-offload -ub 64 -ctk q4_0 -ctv q4_0 -fa on`, CTX=131072 NP=2,
temp 0), stock `46eb174` vs patched `b12628`+patch, fresh prefill per
binary (reps 2+ hit the warm prefix cache, prompt_n=4, so they measure
decode only):

| metric | stock | patched | delta |
|---|---:|---:|---:|
| decode, 4.8k ctx (t/s) | 5.64 / 5.55 | 7.30 / 7.15 | **+29%** |
| decode, short ctx (t/s) | 5.69 / 5.67 | 7.31 / 7.45–7.57 | **+30%** |
| prefill, 4.7k (t/s) | 23.1 | 24.1 | +4% |
| prefill, short (t/s) | 21.0 | 24.2 | +15% |
| deployed build re-check | — | 7.04 t/s decode, 27.3 t/s prefill | +26% |

Decode +26–30% — matches upstream's range despite the different GPU
generation and the CPU expert bottleneck (the fused ops were a real
bottleneck here too). Prefill gains are smaller because prefill streams
experts from RAM. Output coherent (chat sanity check). Adopted: pin
moved `46eb174` → `b12628` (the patch targets it exactly), patch vendored
at `scripts/patches/`, `build.sh` applies it idempotently (`git apply
--check`). Rollback: checkout the old pin; `build.sh` then skips the
patch automatically.

Also adopted from the same repo (client-side, hardware-independent):
compaction as a continuation of the live context (~99% KV reuse, 96 s →
16 s upstream) and the effort-stability rule (the effort line sits at the
prompt start, so switching `reasoning_effort` per request invalidates the
whole prompt cache) — both now in README "Inkling 2 Mini (default)".

## Inkling 2 Mini: where decode time actually goes **[clean]**

Question after the shader-fusion win: what limits decode at 6.9 t/s now?
Three probes on the shipped config (fused build, Vega rung):

1. **GPU kernel time** (`GGML_VK_PERF_LOGGER=1`): the fused decode graph
   totals **~1.2 ms/token** (dominated by the Q8_0 QKV/O MUL_MAT_VEC
   projections; FLASH_ATTN ~126 µs per global-layer call; the fused
   Inkling ops — SSM_CONV_DECODE, DEPTH_MIX, CONTROL, TOPK_MOE — are
   microseconds). Caveat: the perf logger **crashes this build at model
   load** (`GGML_ASSERT(ctx->compute_ctx.expired())`,
   ggml-vulkan.cpp:16404) after printing ~50 graphs — do not ship it
   enabled; the numbers above come from the dump it printed first.
2. **Server CPU during a full request** (per-process /proc tick sampling,
   prefill + 128-token decode, 197 s wall): **8.4 core-s = 0.04 cores
   average** (user 4.9 s, sys 3.5 s). The CPU is essentially idle —
   expert FLOPs and RAM bandwidth are NOT the bottleneck (the earlier
   13 core-s reading was over the whole request window, not the decode
   window; same ~0.05-0.06 cores).
3. **`-ub` sweep** via `LOOP_LADDER="0:64|128|256"` (guard-protected):
   `-ub 128` and `-ub 256` **do not fit the Vega** — the fit check falls
   back to pure CPU (decode 4.4 t/s, prefill 15-17 t/s). `-ub 64`
   stays; the sweep is a measured negative.

Arithmetic: decode at 6.9 t/s = 145 ms/token, of which ~1.2 ms is GPU
kernel execution and ~2 ms is CPU compute. The remaining ~97% is
**per-dispatch launch overhead**: the fused build still issues ~1,881 GPU
dispatches per token (down from 7,145 — hence 5.6 → 6.9 t/s), and at
~75 µs of effective gap per dispatch on this Vega + Mesa/radv stack the
GPU sits idle between tiny kernels. Upstream's numbers (26 ms/token on
gfx1151 with AMD's proprietary Windows driver) are consistent: same
dispatch count, ~10× lower launch cost.

What follows for the lever list:

* **DPM `high` measured +33% anyway** (decode 6.9 → 9.27 t/s, two
  reps; prefill 24 → ~30 t/s) — the prediction of single-digit % was
  wrong: locked clocks shrink the per-dispatch gap too, not just kernel
  execution. It is the cheapest big lever on the Vega-only path; the
  catch is that it is a root setting that resets at boot (README has
  the command; persistence via the bundled `scripts/dpm-high.service`
  systemd unit) and raises heat.
* **Deeper fusion is the real CPU-GPU lever**: every fused op removes
  ~75 µs/token. The vkopt author's wave direction (more fused subgraphs)
  is exactly right; a Wave-4 patch or upstreaming the existing one is
  the highest-value software work available.
* **eGPU (1070)** gains a second way: NVIDIA's driver launch overhead is
  ~10× lower, so the same 1,881-dispatch graph costs far less in gaps —
  in addition to the dedicated-compute benefit already documented.
* **DSpark speculative decoding** (#32218) amortizes the per-token fixed
  cost over multiple tokens per verify — structurally the right fix for
  a launch-overhead-bound decoder.
* Pure-CPU rung shows the same signature (0.5 cores busy at 4.4 t/s):
  ggml's CPU path for this arch is dominated by tiny-op overhead too,
  not FLOPs.

## Inkling 2 Mini: DSpark speculative decoding **[clean]**

Upstream landed DSpark support (#32218, `33aeb17f`) — the drafter the
model card ships (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.4 GB, lossless:
standard speculative sampling over a DFlash + Markov-head drafter).
Measured on the stock `33aeb17f` build, shipped flags, DPM high:

| config | decode t/s | notes |
|---|---:|---|
| fused build, no spec (previous default) | 9.27 | b12628 + vkopt fusions |
| stock, no spec | ~5.6 | 33aeb17f base |
| stock + DSpark, drafter on GPU | 9.5–12.8 | acceptance 0.61–0.86, mean 2.8–3.5 drafted/verify |
| stock + DSpark, drafter on CPU (`-ngld 0`) | 10.2 | **shipped** |

VRAM is the deciding factor: the drafter on the GPU costs ~+1500 MiB
device-side (weights + DFlash target-feature buffers + draft KV) — peak
measured 5916 MiB, over the 5500 cap, and guard.py correctly killed the
first shipped attempt (the launch fit check did not budget the drafter).
With the drafter on the CPU the device cost is ~+480 MiB (peak 4879).
The fit check now adds `DRAFT_MIB` (480 CPU drafter / 1500 GPU drafter)
to the rung footprint, so the LOOP_LADDER adapts: `0:64` + DSpark at a
light desktop, `0:32` when the desktop holds more VRAM — at `0:32`
prefill drops to ~15 t/s (dispatch-bound, same disease as decode) from
~24–30 at `0:64`.

Shipped: pin `33aeb17f` (stock — the fusion patch does not port: upstream
refactored the Inkling graph in between — `block_stack`, `slice_2d`, and
a messages layout change the fused CONTROL shaders assume; a naive
3-way resolution risks silent numeric breakage, so the port is pending).
DSpark on by default (`MTP=1`, `SPEC_TYPE=draft-dspark`, `NGLD=0`,
`DNMAX=3`); `MTP=0` restores plain decoding. The fusion and speculation
levers attack the same per-token fixed cost (dispatch gaps) and should
compound once the fusion is ported — that port is the top software
follow-up.

## Inkling 2 Mini: fusion port to the DSpark graph — engages, does not compound **[clean]**

Ported the vkopt fusion hooks onto the `33aeb17f` graph (the 3-way apply
conflicted in the 3 Inkling model files; the Vulkan-side and
llama-graph.cpp hunks applied cleanly). The port re-expresses the
patch's restructuring on upstream's current code, preserving upstream's
operand orders and layouts: `block_stack` with per-block RMS norms
(`push_block` — identical math to norm-after-concat, since rms_norm
normalizes each depth row independently), pass-level bank-state
precompute in `inkling2_loop`, `mix_states` with hoisted transpose,
cached F32 attention-mask casts, cached zero sinks, single-token
convolve/sinks/control fast paths, and forward-expand placement for the
subgraph fuser. Two upstream deltas forced adaptations: the messages
relayout (`[LOOP_CTRL_COUNT, n_embd, n_tokens]`) makes per-ctrl slices
strided in n_embd, so the b12628 no-copy decode slice does not transfer
(contiguous copies stay; `ggml_reshape_2d` on a strided view asserts —
found by the first build crashing at load); and `mix()`'s swapped
`mul_mat` operand order changes the `mixed` tensor layout, so its
slicing keeps upstream's cont form.

Measured (Vega, experts on CPU, DPM high):

| build | decode, no spec | decode, DSpark |
|---|---:|---:|
| stock `33aeb17f` | 5.6 t/s | 10.2 t/s |
| ported fusion | **8.3–8.9 t/s** | ~9–10 (noise-indistinguishable from stock) |
| b12628 fusion (previous) | 7.0–7.6 t/s | n/a |

The fusion engages and beats the original b128 port (the block_stack /
pass-bank restructure removes graph nodes beyond the shader fusions).
But it does **not compound with DSpark**: the verify pass runs the
target graph at n_tokens = 2–4 (the drafted batch), so the single-token
decode fast paths (`ssm_conv_decode`, direct per-head sinks, private-norm
control) never execute during verify — speculation removed exactly the
workload the fusion optimizes. Outputs drift vs upstream numerics (fp
reassociation in the restructured op order), as with the b12628 fusion
build; outputs stay coherent.

Shipped default stays **stock `33aeb17f` + DSpark (10.2 t/s)** — the
ported build is neutral with DSpark on and carries numerics drift. The
port is persisted at
`znation/llama.cpp` branch `inkling-vk2-port` (commit `60968c13`) for a
no-spec rung (`MTP=0` + fusion would be 8.6 vs 9.3 — still worse than
DSpark) and for future verify-shaped fusion work: fusing the 2–4-token
verify graph is the remaining compound, and needs upstream's graph to
expose batch-size-agnostic fusion patterns.

## Inkling 2 Mini: DSpark draft-chain sweep — n-max 3 stays **[clean]**

The 27B MTP path's lesson (n-max 6 + p-min 0.5 = +18%) does not transfer
to DSpark. DNMAX sweep on the shipped config (short prompts, two each):

| DNMAX | decode t/s | acceptance | mean drafted/verify |
|---|---:|---:|---:|
| **3** | **10.32 / 9.29** | 0.75 | 3.26 |
| 6 | 8.83 / 7.77 | 0.52 | 4.10 |
| 9 | 7.44 / 6.66 | 0.41 | 3.85 |

The drafter's per-token quality degrades with chain length (acceptance
0.75 → 0.52 → 0.41), and rejected draft positions still cost verify batch
width and drafter compute — the amortization upside of bigger verify
batches is eaten by the waste. DNMAX=3 (the unsloth default) stays;
`DNMAX=` remains the knob for workloads with measurably higher acceptance.

## Inkling 2 Mini: throughput-max slot config **[clean]**

User call 2026-11-29: overall throughput over per-agent depth (the 64k×2
requirement is relaxed). With decode dispatch-gap-bound, two concurrent
streams batch into one graph (n=2) — the per-token gap cost is shared, so
np2 concurrency adds aggregate throughput on the current build (the old
"np2 buys little" result was the CPU-bound build). And dropping the pool
to CTX=65536 frees enough VRAM for the DSpark drafter on the GPU
(+9% solo over the CPU drafter, measured earlier).

| config | solo t/s | 2-stream aggregate t/s | VRAM peak |
|---|---:|---:|---:|
| CTX=131072 NP=2, CPU drafter (2×64k) | 10.2 | 10.7–12.1 | ~4880 |
| **CTX=65536 NP=2, GPU drafter (2×32k) — shipped** | **11.1** | **11.8–13.7** | **4341** |

Shipped: `CTX=65536 NP=2 NGLD=99` (drafter on the Vega). 64k rungs:
`CTX=131072 NP=2 NGLD=0` (12.1 aggregate) or `CTX=65536 NP=1 NGLD=99`
(12.8 solo); gaming-proof: `CTX=65536 NP=1 NGLD=0` (~2741 MiB). pi/omp
`contextWindow` → 32000. The dispatch-gap model predicts the aggregate
gain grows with stream count until kernels saturate — np4 was unstable on
the old build and is untested here; re-measure if a third worker appears.

## Inkling 2 Mini: fusion vs batched shapes — the compound is closed **[clean]**

Decisive test for fusing the DSpark verify graph (n_tokens 2–4): the
ported fusion's win is entirely single-token. Paired no-DSpark
measurements, CTX=65536 NP=2 (2-concurrent decode produces n=2 graphs —
the same shape class as the DSpark verify):

| build | solo | 2-conc aggregate |
|---|---:|---:|
| stock | 6.96–7.27 | 8.16–10.20 |
| ported fusion | 7.74–8.13 | 8.51–10.67 |

At batched shapes the advantage vanishes. Cause: the largest dispatch
reduction (`ssm_conv_decode`, 192 convs) is gated on
`n_seq_tokens == 1 && n_seqs == 1` — the recurrent short-conv state only
slides within one token's window, so at verify shapes the graph reverts
to the unfused 4-lag path (~3,000 extra dispatches), cancelling the
savings. The batch-agnostic fusions (DEPTH_MIX, CONTROL, REL_BIAS,
L2_CLIP, SITU, TOPK_MOE — their `can_fuse` conditions have no n_tokens
gate) engage but are a minor share of kernel time.

Generalizing `ssm_conv_decode` to batched sliding windows means a new
recurrence-sensitive shader (token t's window includes tokens t-1..t-3
of the same ubatch) for an estimated ~10–20% decode — poor return vs the
eGPU. Line closed; the port stays on `inkling-vk2-port` as the no-spec
rung and the base if upstream ever ships batched conv fusion.

## Inkling 2 Mini: batch-threads and load-mode probes **[clean]**

Two probes on the shipped config (CTX=65536 NP=2, GPU drafter, DPM high):

* **`-tb 16`** (batch threads on the 8c/16t i9, vs shipped `-tb = -t = 8`):
  prefill 25.6 → 17.6 t/s and decode 11.1 → 4.49 t/s — SMT threads contend
  on the expert gather. Negative on both axes; `-tb = -t = 8` stays.
* **`--load-mode none`** (the server's own warning suggests it with CPU
  tensor overrides + mmap): prefill 24.7 vs 25.6 t/s, decode 9.88 vs 11.1,
  VRAM +284 MiB, and the CPU fully busy during prefill (7.8 cores) where
  the mmap build idles. No win — but it explains the prefill mechanism:
  prefill is CPU expert-compute-bound (~18.7 GFLOP/s/core, reasonable for
  IQ4_NL MoE gather), and with mmap the same compute stalls on page
  faults for the same wall time (fault stalls are not CPU time, which is
  why the mmap prefill profiled as "0 cores idle"). Prefill ~25 t/s is
  near the CPU expert ceiling; the lever is moving experts off the CPU
  (eGPU), not thread or load-mode tuning.
