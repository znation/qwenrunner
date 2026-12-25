# qwenrunner — measured results (MacBook Pro M1 Pro)

All numbers were measured on this host, serially, through `scripts/guard.py`,
with **Low Power Mode on** (the owner keeps it on; every record carries
`low_power_mode: true`). Nothing is extrapolated unless it says so. The original
target's measurements — a 2019 Linux iMac with a Vega 48 and a GTX 1070 eGPU —
are in git history: [`RESULTS.md` at `416faf6`](https://github.com/znation/qwenrunner/blob/416faf6/RESULTS.md).

Raw records are in `results/`. The `logs/` paths cited below are local files:
this branch does not track logs, so the figures taken from them (perplexity,
buffer sizes, graph splits, the short-context IQ3_XXS rate) are quoted here.

## Host

| | |
|---|---|
| Machine | MacBookPro18,1 (16-inch, 2021), Apple M1 Pro |
| CPU | 8 performance + 2 efficiency cores, armv8.4-a + dotprod (no i8mm) |
| GPU | 16-core, Metal 4 (`MTLGPUFamilyApple7`), no tensor cores |
| Memory | **16 GiB unified** — CPU, GPU and desktop share it |
| Metal working set | `recommendedMaxWorkingSetSize` = 12 713 MB (12 124 MiB) |
| OS | macOS 27.0 (26A428), **Low Power Mode on**, on AC |
| Swap | dynamic (encrypted), 2 GiB at start |

## Build

llama.cpp pinned at `aa5e0092fdb8980b9e89498dfb73049b4fe204c2` (build 11487),
Metal + Accelerate BLAS + CPU (`-mcpu=native+dotprod+noi8mm`), shaders embedded,
AppleClang 21. `scripts/build.sh` reproduces it; only cmake is needed beyond the
Command Line Tools. The pin is two days old and already has Metal
`GATED_DELTA_NET`, `draft-mtp` and `draft-dflash`.

## The constraint that decides everything

**The Mac must stay responsive, and 16 GiB has to hold the desktop, a 27B model
and a 128k KV cache.** Three things make that hard:

* **Metal wires what it uses.** Every GPU buffer — weights, KV cache, compute —
  is pinned by llama.cpp's residency sets, and wired pages can never be paged
  out to make room for the desktop.
* **Weight spill is not free here.** Layers left on the CPU are an mmap the
  kernel may evict, and when it does they are re-read from the SSD on *every
  token*. That saturates the disk every other app pages in from.
* **The desktop is the other tenant, and its baseline drifts.** System wired
  memory with no model loaded moved between 1.7 and 4.5 GiB within the hour
  (Apple Intelligence's on-device model loads and unloads on its own), the same
  way the iMac's desktop VRAM drifted 746–2188 MiB.

### What froze the Mac (and what did not)

The first exploratory runs (`results/mac_explore_server.jsonl`) kept the 128k
KV cache in Metal and left 6–16 layers of UD-IQ3_XXS on the CPU:

| `-ngl` (output on CPU) | pp t/s | gen t/s | read from SSD | wired peak | free % min | pressure |
|---|---|---|---|---|---|---|
| 49 | 26.54 | **0.351** | **148.7 GB** | 12 776 MiB | 6 | warn |
| 55 | 34.24 | **0.445** | **102.6 GB** | 13 060 MiB | 5 | critical |
| 59 | 36.33 | **0.525** | **78.2 GB** | 13 782 MiB | 3 | critical |

One 5k-token prompt plus 64 generated tokens re-read the CPU-resident layers
from disk ~once per token, and **the owner reported the Mac freezing** while
these ran. The guard of the time killed only after 15 s of *continuous* critical
pressure — and pressure oscillated between warn and critical, so it never fired.

By contrast, configurations that wire *more* but never thrash did not stall the
desktop at all. The stall probe (below) read **11 ms median / 21 ms max** at
12.5 GiB wired and 7 % free, and **7.8 / 13.2 ms** for the all-GPU 8k reference
at 13.2 GiB wired. Wired memory and the free-percentage are poor proxies for
"frozen"; sustained SSD thrash is the real cause.

## Method: what makes a measurement here trustworthy

* **The guard kills early, on the signal that matters.** `scripts/guard.py` now
  measures desktop stalls directly — once a second it execs `/usr/bin/true` and
  re-touches one 16 MiB slice of 128 MiB it otherwise leaves idle ~8 s, timing
  both (idle: ~4–14 ms). Two probes over 1 s, or one over 3 s, kill the run.
  Backstops: system wired > 13 GiB, memory-free % < 5 for 5 s, critical pressure
  for 2 s, swap growth > 1 GiB. Never run a model with these disabled.
* **Record the desktop.** Every record carries `bg_cpu_pct` (host CPU busy
  excluding the run), `wired_baseline_mib`, `gpu_mem_baseline_mib` and
  `low_power_mode`. Background daemons were active through most of this work
  (`mediaanalysisd` at 114 % CPU, Spotlight indexing each new GGUF, XProtect
  scanning downloads) — `bg_cpu_pct` ran 9–37 %. Rates measured at very
  different `bg_cpu_pct` are not comparable; the thread sweep below repeats its
  winner to show the spread.
* **`llama-bench` never allocates the 128k cache.** Its context is
  `n_prompt + n_gen + n_depth`. On this host the 2.25 GiB cache is what decides
  whether a layout fits, so every layout result below comes from
  `scripts/server_ab.py`, which runs `llama-server -c 131072` exactly as
  `serve.sh` does.
* **Buffer sizes print only at `-lv 4`.** `llama-server -lv 3` hides
  `load_tensors` / `llama_kv_cache` / `sched_reserve` sizes.

## Metal mapping: why `-ngl` alone frees nothing

With mmap (the default), llama.cpp wraps **one** Metal buffer around the
contiguous file range spanning every GPU-assigned tensor. Both unsloth's and
ISTA-DASLab's GGUFs store `output.weight` at file offset 0 and
`output_norm.weight` right after it, and the output layer is always the first
one offloaded — so the mapped (and wired) range covers almost the whole file at
any `-ngl` (UD-IQ3_XXS, 128k, `-lv 4` loads):

| flags | `MTL0_Mapped` | `CPU_Mapped` |
|---|---|---|
| `-ngl 44` | **10 083 MiB** | 2 943 MiB |
| `-ngl 49 -ot 'output\.weight=CPU'` | 9 401 MiB | 9 225 MiB |
| `-ngl 49 -ot '^output=CPU'` | **7 079 MiB** | 2 322 MiB |

**`-ot '^output=CPU'` is required for any partial offload** — pinning only
`output.weight` leaves `output_norm.weight` (20 KiB) holding the range open.

## Choosing the model

UD-Q4_K_M (16.46 GB) and UD-Q3_K_XL (13.15 GB) cannot run without the thrash
above. UD-IQ3_XXS (10.93 GB) runs well only with the cache out of the way —
**61.3 t/s prompt, 7.64 t/s generation** at short context, all on Metal
(`logs/mac/explore2.log`) — but needs ~12 GiB of Metal at 128k
(`kIOGPUCommandBufferCallbackErrorOutOfMemory` at every `-ngl` from 99 down to
44 before the mapping fix), which leaves the desktop nothing.

With the owner's priority set to *responsive Mac first*, the model is
**ISTA-DASLab's GSQ-RCO IQ2_S** (`Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf`, 9.61 GB,
2.75 bpw, MTP head included): blocks 7 788 MiB, output 644 MiB, token embedding
388 MiB. Its card reports wikitext perplexity 7.39 vs 7.05 for BF16 (ahead of
unsloth's larger UD-Q2_K_XL at 7.54) and reasoning scores near BF16 and level
with UD-Q2_K_XL. Perplexity on this repo's corpora is below — and is less kind.

## Layouts at 128k

GSQ-RCO IQ2_S, `-c 131072 -fa on -ctk q4_0 -ctv q4_0 -np 1 -ngl 99`
(`results/layout_128k.jsonl`, `results/layout_ref.jsonl`):

| layout | result | wired peak | free % min | stall p50/max |
|---|---|---|---|---|
| KV on Metal, output on CPU, `-ub 256` | ✗ killed at load: wired 14 570 MiB, free 1 %, critical | 14 570 | 1 | 8.4 / 10.3 ms |
| KV in CPU memory (`-nkvo`), output on Metal | ✗ killed at load: wired 13 503 MiB | 13 503 | 5 | 6.4 / 9.3 ms |
| **`-nkvo`, output on CPU** | **runs** | 10 803–12 571 | 7–20 | ≤ 33 ms |
| reference: KV on Metal at **8k** context | 59.96 pp / **6.62** gen | 13 174 | 7 | 7.8 / 13.2 ms |

**Only `-nkvo` with the output head on the CPU fits at 128k.** It works because
the 2.25 GiB q4_0 cache then lives in ordinary memory: llama.cpp zero-fills it,
macOS compresses the untouched pages, and it costs RAM only as a conversation
fills it — whereas a Metal KV buffer is wired in full at load. Measured with
`vmmap -summary` on a running server: the anonymous region holding the cache was
**2.5 GiB virtual, 303 MiB resident, 2.1 GiB compressed** (swap unchanged).

The price is generation speed. `-nkvo` moves the recurrent (DeltaNet) state to
the CPU along with the KV cache, so the token graph splits between Metal and the
CPU at every layer: **323 graph splits** against **3** with everything on Metal
(`-lv 4`, `sched_reserve`). Prefill barely notices (55–60 t/s either way);
generation drops from 6.6 to ~3.1 t/s.

## Tuning the `-nkvo` layout

`-ub 256`, ~500-token prompt (`--prompt-chars 2000`), `--n-predict 128`
(`results/nkvo_levers.jsonl`):

| arm | pp t/s | gen t/s | free % min | pressure | `bg_cpu_pct` |
|---|---|---|---|---|---|
| `-t 8` | 49.10 | 2.589 | 16 | normal | 22.5 |
| `-t 8 --poll 100` | 51.10 | 2.660 | 18 | normal | 19.9 |
| `-t 6` | 51.52 | 2.802 | 11 | warn | 30.8 |
| **`-t 4`** | 56.78 / 58.83 | **3.121 / 3.152** | 18 / 20 | normal | 23.1 / 9.1 |
| `-t 3` | 59.62 | 3.116 | 20 | normal | 9.9 |
| `-t 2` | 59.99 | 3.179 | 21 | normal | 18.7 |
| `-t 4` + MTP (`-ctkd q4_0 -ctvd q4_0`) | 45.29 | 2.286 | 7 | warn | 35.2 |

* **Fewer threads are faster here** — the CPU side of a 323-split graph is many
  tiny ops, and each one is a barrier across every thread. 2–4 threads are
  equivalent (3.12–3.18); 8 is 18 % slower. `-t 4` keeps headroom for CPU
  attention at depth.
* **MTP does not pay in this layout**: 92/105 drafts accepted, yet generation
  *fell* to 2.29 t/s. The draft head adds its own split-heavy graph, and its
  memory pushed free memory to 7 %. With the default f16 draft cache it breached
  the 1 GiB swap cap outright.

## Generation and prefill at depth

serve.sh's layout (`-nkvo -ot '^output=CPU' -ub 256 -t 4`, `-c 131072`) with
the first 136 000 characters of `data/prompt_128k.txt` — Project Gutenberg 1342,
the same text as the iMac's 128k run — and `--n-predict 64`
(`results/nkvo_depth.jsonl`):

| depth | prompt t/s | gen t/s | free % min | pressure | stall max | swap + |
|---|---|---|---|---|---|---|
| ~500 (`results/nkvo_levers.jsonl`, `-t 4`) | 56.78 / 58.83 | 3.121 / 3.152 | 18 / 20 | normal | 18 ms | 0 |
| **32 691** | **51.73** | **2.018** | 10 | warn | 25 ms | 185 MiB |

(`footprint_peak_mib` is flat at ~3.0 GiB across depths and is not shown: it
counts the cache's compressed zero pages from the start, so filling the cache
moves pages from compressed to resident without changing it. Free % is the
column that tracks the fill.)

* **Prefill holds up with depth**: 59 → 52 t/s from 0.5k to 32k (10.5 minutes
  for 32k tokens), and the continuation was coherent text from the novel.
* **Generation pays for CPU-side attention**: 3.15 → 2.02 t/s (−36 %) at 32k —
  the cost of keeping the cache out of wired Metal memory.
* The desktop stayed responsive throughout: stall probes 3.7 ms median / 25 ms
  max over the 11-minute run.

## Serving knobs

serve.sh's layout, ~500-token prompt, `--n-predict 128`, all arms with
`--cache-ram 0 --ctx-checkpoints 4`, the two `-ub` pairs interleaved
(`results/serve_knobs.jsonl`):

| arm | pp t/s | gen t/s | free % min | stall max | `bg_cpu_pct` |
|---|---|---|---|---|---|
| `-ub 256 -np 1` | 55.33 / 59.22 | 3.123 / 3.129 | 11 / 18 | 29 / 23 ms | 21.9 / 13.8 |
| `-ub 512 -np 1` | 59.63 / 60.06 | 3.126 / 3.117 | 17 / 17 | 16 / 29 ms | 7.0 / 13.0 |
| `-ub 256 -np 2 -kvu` | 59.64 | 3.103 | 17 | 9 ms | 12.1 |

* **`-ub 256` and `-ub 512` are indistinguishable** once background load is
  matched (the 55.33 arm ran at 21.9 % `bg_cpu_pct`). 256 keeps a slightly
  smaller Metal compute buffer, so it stays.
* **Two slots cost nothing measurable.** With `-kvu` both slots share the 128k
  pool and each may use all of it (`n_slots = 2, n_ctx_slot = 131072,
  kv_unified = 'true'`). An agent's side request — a title, a summary — then
  takes the second slot instead of evicting the main conversation, which at
  depth would cost a re-prefill of tens of minutes. serve.sh uses `-np 2 -kvu`.
* `--cache-ram 0 --ctx-checkpoints 4` are set from memory arithmetic, not a
  speed measurement: llama-server's defaults allow 8 GiB of saved prompt states
  and up to 32 recurrent-state checkpoints per slot (each the 150 MiB DeltaNet
  state), which this machine cannot hold alongside the model.

## Quality: perplexity

`llama-perplexity -c 512 --chunks 40` on `data/ppl_corpus.txt` (Project
Gutenberg 1342, 184 k tokens) — the exact protocol of the iMac measurements, so
the archived numbers compare directly (`results/ppl.jsonl`,
`logs/ppl-GSQ-RCO-IQ2_S.log`; the iMac logs are under `logs/` at
`416faf6`):

| quant | file | PPL | Δ vs UD-Q4_K_M |
|---|---|---|---|
| UD-Q4_K_M (iMac default) | 16.46 GB | 3.9057 ± 0.086 | — |
| UD-Q3_K_XL | 13.15 GB | 4.4392 | +13.7 % |
| UD-IQ3_S | 12.04 GB | 4.8361 | +23.8 % |
| UD-Q2_K_XL | 9.83 GB | 6.2984 | +61.3 % |
| **GSQ-RCO IQ2_S (this default)** | 9.61 GB | **6.8149 ± 0.162** | **+74.5 %** |

**This is the cost of fitting.** On this corpus the GSQ-RCO quant trails
unsloth's UD-Q2_K_XL — which needs only 161 MiB more Metal (7 949 vs 7 788 MiB
of blocks) — even though ISTA-DASLab's own card puts the two level on
reasoning benchmarks (AIME25 100 / 100, GPQA-D 86.36 / 86.87, LCB v6 82.29 /
82.28) and IQ2_S ahead on wikitext (7.39 vs 7.54). A famous novel is
memorization-heavy, and memorization is the first thing low-bit quantization
loses — and the second corpus agrees with that reading:

| quant | PPL on `data/eval_corpus.txt` (llama.cpp README, 6 chunks) | Δ |
|---|---|---|
| UD-Q4_K_M | 4.0136 ± 0.267 | — |
| UD-Q3_K_XL | 4.1417 | +3.2 % |
| UD-IQ3_S | 4.1614 | +3.7 % |
| UD-Q2_K_XL | 4.3511 | +8.4 % |
| **GSQ-RCO IQ2_S** | **4.1536 ± 0.268** | **+3.5 %** |

(`logs/ppl-eval-GSQ-RCO-IQ2_S.log`.) On ordinary technical prose the 2.75 bpw
GSQ-RCO quant sits with the 3-bit unsloth quants and ahead of UD-Q2_K_XL; on the
memorized novel it falls behind UD-Q2_K_XL. Six chunks carry a ±6.5 % standard
error, so this corpus cannot rank quants that close — the iMac work found it
understated gaps 3–7× — but it rules out "uniformly worse". The two corpora
disagree on GSQ-RCO IQ2_S vs UD-Q2_K_XL and the vendor's benchmarks call them
level, so serve.sh keeps the GSQ-RCO file. UD-Q2_K_XL (9.83 GB, same layout,
MTP head included) is the alternative if recall of well-known text matters
(`MODEL=models/Qwen3.8-27B-UD-Q2_K_XL.gguf ./serve.sh`) — its quality numbers
are from the iMac, and its speed and fit have **not** been measured here.

## A genuine 128k context

The whole of `data/prompt_128k.txt` (~130 800 tokens — the iMac's 128k prompt)
through serve.sh's layout, `--n-predict 32`.

**First attempt, harness limits** (`results/full_128k.jsonl`): prefill ran
**51 minutes and reached 108 544 tokens (83 %)** before the 1 GiB swap cap
fired — at 36.4 t/s average, the per-batch rate falling from ~56 t/s at the
start to ~25 t/s past 100k as CPU-side attention grew. The desktop never
stalled: probes **4.6 ms median, 36.5 ms max** across the 51 minutes; critical
pressure for 0.2 s in total; free memory bottomed at 6 %.

That is the inherent cost of *using* 128k on 16 GiB: the cache's 2.25 GiB
becomes resident as it fills, and some of it has to come from idle desktop
memory (+1041 MiB of swap here). A 1 GiB swap cap therefore makes a full 128k
context impossible by construction, so **serve.sh allows 3 GiB of swap growth**
and keeps the stall probe as the limit that protects the desktop.

**serve.sh smoke test** (`results/serve_e2e.jsonl`, phase `smoke`): loads in
8.1 s; `/v1/chat/completions` "Reply with exactly: pong" returns `content:
"pong"` (80 characters of reasoning, 23 completion tokens at 3.19 t/s); SIGTERM
to serve.sh exits 0 and leaves no `llama-server` behind; guard: no violation,
stall max 18.5 ms, free ≥ 16 %, pressure normal, Low Power Mode on.

**Second attempt, through `./serve.sh` itself** (3 GiB swap cap;
`results/serve_e2e.jsonl`, phase `full128k`; `logs/mac/serve_e2e-full128k.out`):

| | MacBook, serve.sh | iMac, archived |
|---|---|---|
| prompt | 130 729 tokens in 3 901 s = **33.51 t/s** (65 min) | 29.79 t/s (73 min) |
| generation at 130k depth | 4 256 ms/token = **0.235 t/s** | 1.19 t/s |
| desktop | stall probes 4.3 ms median / **102.7 ms max**; critical pressure 0.7 s in total; free ≥ 7 %; swap +1 909 MiB | display-GPU cap held |
| teardown | SIGTERM → exit 0, no `llama-server` left | — |

The continuation was coherent text from the novel, and the guard never fired.
**128k works on this Mac without freezing it, and prefill is faster than the
iMac's — but generation at full depth is 5× slower**, because attention over
the whole cache runs on the CPU (each token scans 130k q4_0 entries in 16
layers). Generation cost by depth, all `-t 4`:

| depth | gen t/s |
|---|---|
| ~500 | 3.15 |
| 32 691 | 2.02 |
| 130 729 | 0.235 |

More threads do not rescue depth: at 32 691 tokens `-t 8` gave **2.095 t/s
generation vs 2.018** for `-t 4` (+4 %, inside the noise of a busy desktop) and
**49.17 vs 51.73 t/s prompt** (`results/nkvo_depth.jsonl`, arm `d32k-t8`). The
deep-context cost is the layout — attention and DeltaNet state on the CPU, with
323 Metal↔CPU splits per token — not a thread count, so `-t 4` stays (18 %
faster than `-t 8` at shallow depth, equal at 32k).

## Still open

* **Generation deep in a long context.** 0.235 t/s at 130k is the price of
  keeping the 128k cache out of wired memory. The ways out are all outside this
  tree today: a ~7 GiB model whose cache fits on Metal beside it (e.g.
  UD-IQ2_XXS, 7.27 GB — untested here, and lower quality again); a llama.cpp
  option to keep the recurrent state on Metal while only the KV cache lives in
  CPU memory (that would cut the 323 splits to ~32; not available at this pin);
  or a KV type below q4_0 (none exists).
* **UD-Q2_K_XL** (9.83 GB) is the closest alternative model — better on the
  memorized-novel corpus, level on the vendor's benchmarks — but its speed and
  fit were not measured on this Mac.
* **DFlash2 speculative drafting** (`--spec-type draft-dflash`, a 1.1 GB draft)
  was not tried: it needs another download and another ~1.2 GiB, which this
  layout does not have to spare, and MTP already lost here.
* **`GGML_METAL_RESIDENCY_KEEP_ALIVE_S`** (default 180 s) controls how long the
  ~9 GiB of Metal memory stays wired after the last request. A shorter value
  would hand it back to the desktop sooner when the server idles, at the cost of
  re-wiring on the next request. Untested.
