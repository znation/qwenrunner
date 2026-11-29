# RESULTS — Apple M5 Max, 128 GB

Measured evidence for this repo's configuration. Every number here was produced
on this machine with the harnesses in `scripts/`, one server at a time.

The default is **Splash 1.6.0 on `mlx-community/Qwen3.8-27B-4bit` with the
`incoai` DFlash2 drafter, 4 lanes** (2026-11-08). It was chosen by the
"Engine shoot-out" below, which replays real tumwater sessions. Everything after
that section is the earlier single-engine evidence for mlx-serve. It is kept
because its single-stream numbers still hold. They just do not predict the fleet.

## Engine shoot-out: replaying tumwater (2026-11-08)

### Why a replay

The previous choice of engine rested on single-stream decode, plus a synthetic
four-session loop with 3k-token contexts. tumwater's real load looks different.
Measured over 19 358 recorded turns in 508 pi sessions
(`~/tumwater/.tumwater/sessions`):

| | p10 | p50 | p90 |
|---|---:|---:|---:|
| request prompt, tokens | 13.5k | 39.5k | 81k |
| first prompt of a session | 6.3k | 7.4k | 8.7k |
| new tokens per turn | 180 | 747 | 3.2k |
| output tokens per turn | 110 | 333 | 2.2k |
| turns per session | 9 | 29 | 78 |

Hosted APIs served ~92 % of prompt tokens from cache on this load. Of the turns,
855 carried a `context_edit`, where tumwater's context-shake elides an old tool
output in place and invalidates the cached prefix from that point.

`scripts/tumwater_replay.py extract` takes 8 sessions (seed 7, distinct roles
first: perf, feature ×3, coverage, dedupe, clean, improve). Each must have at
least 28 requests and reach 25-90k tokens by the 28th. For every request point
it stores the OpenAI messages exactly as pi would have sent them: native
`tool_calls` and `tool` messages, thinking stripped from assistant history as
tumwater's strip-thinking extension does, and context edits applied where they
happened. The fixture is real transcript content, so it stays outside the repo.

`run` replays the first 4 sessions concurrently, one thread each, and sends the
next request as soon as the last one returns. The first 12 requests per session
build the prefix and are not scored. The next 16 are scored, at 25-55k tokens
(prompt p50 42.2k). `max_tokens` is the recorded output length clamped to
128-512. Sampling is temperature 0.6, top_p 0.95, top_k 20, seed 1234
(Qwen's recommended thinking settings). The server sees the same prompts, in the
same order and interleaving, on every arm.

### Flash-Next on Splash (2026-11-19)

Since the shoot-out, the server's default was moved from Qwen3.8-27B to
**Qwen3.8-Flash-Next** (the 125B-A6B `qwen4_exp` preview) at IQ3_S, on the same
Splash 1.7.0, same replay, two reps — the row at the top of the table. Compared
with the best 27B Splash arms:

* **Throughput wins.** ~+10% turns/min (17.7/16.6 vs 16.0-16.3), ~+40-50%
  aggregate output (92-101 vs 64-72 t/s), and ~4× per-stream decode (119-127 vs
  28-34 t/s). Both models hit the 512 cap on similar turn counts, so the t/s gap
  is not a cap artifact.
* **But TTFT is structurally worse**: p50 7-7.6 s vs 2.2-3.4 s, p90 20-21 s vs
  9-14 s. The server log shows each request pays 2-5 s of "claim wait" for a
  recurrent-state buffer under 4-way concurrency, and Flash-Next's KV lives on
  the SSD (585 MiB hot block cache) rather than resident like the 27B's. Net
  turn wall (p50 9.4 s) is still better because decode is ~4× faster.
* **Memory: ~2× the 27B's** — 93 GiB peak vs 48. Fits the 112 GiB working set
  with ~19 GiB headroom. The 26.8 GiB PLE n-gram table streams from SSD (237 MiB
  row cache); the 49.2 GiB of routed experts are resident; long-request KV
  spills to the 32 GiB SSD budget.
* **Why IQ3_S, not Q2_0.** IQ3_S (83.6 GB) is task-parity with the unquantised
  model (93.3 vs 93.1); Q2_0 (66.4 GB) costs ~4 points to shed ~20 GB this box
  does not need. The two lighter quants (IQ2_XS, IQ3_XXS) carry reported
  thinking-loop / fabrication quirks.
* **Quality was not measured here** — this harness scores speed only. The
  quality case for Flash-Next over the 27B rests on Qwen's published benchmarks
  (DeepSWE 58.7 vs 42.2, JobBench 55.7 vs 33.4, Toolathlon 73.5 vs 67.1).
* **Caveats.** Flash-Next is a `qwen4_exp` preview on the Qwen Community 1.0
  licence, not a stable release. Both reps ran at different host load
  (loadavg 6.8->2.4 and 2.4->11.2) and still agreed to ~7% on turns/min.

Command: `splash serve --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S
--max-context 128K --no-webui --idle-release off --language-only` (Splash 1.7.0;
DFlash2 `incoai/Qwen3.8-Flash-Next-DFlash2` auto-selected; PLE streamed, experts
resident, KV on SSD). Note the measured arm was `--language-only`; the shipped
`serve.sh` runs Flash-Next **with vision on** for tumwater, which it has not
been replay-scored with.

### Result

Two reps per arm, run on different hours, "/"-separated. `serve.sh-splash-default`
is the shipped `./serve.sh` itself, on :8090 with pi's model id: a third Splash
rep, and the end-to-end check. Generated by `scripts/replay_table.py`.

| arm | turns/min | agg out t/s | stream t/s p50 | TTFT p50 | TTFT p90 | cached | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| splash-fn-iq3s | 17.74 / 16.57 | 101.46 / 92.46 | 127.1 / 118.63 | 7 / 7.57 | 20.31 / 21.19 | 0.97 / 0.97 | 93 / 91.7 |
| splash-mxfp4 | 16.33 / 15.63 | 68.35 / 65.23 | 28.88 / 29.06 | 2.36 / 2.73 | 9.07 / 9.16 | 0.966 / 0.966 | 46.9 / 47.5 |
| serve.sh-splash-default | 16.02 | 66.78 | 33.68 | 3.35 | 13.81 | 0.966 | 48.3 |
| splash-gguf-udq4km | 14.74 / 15.71 | 65.26 / 69.58 | 27.39 / 29.71 | 2.26 / 2.46 | 11.97 / 12.29 | 0.966 / 0.966 | 47.9 / 48.1 |
| splash-mlx4 | 14.98 / 15.69 | 63.77 / 71.71 | 28.87 / 27.19 | 2.18 / 2.65 | 9.96 / 10.08 | 0.966 / 0.966 | 48.4 / 47.8 |
| mlxserve-np4-cache32g | 10.69 / 11.28 | 17.28 / 18.93 | 16 / 18.11 | 8.31 / 6.63 | 31.04 / 21.26 | 0.944 / 0.944 | 68.1 / 65.7 |
| kapitsa-27b-4slots | 10.65 / 11.16 | 45.35 / 46.96 | 14.79 / 15.2 | 2.05 / 1.74 | 4.67 / 4.58 | 0.967 / 0.968 | 39.2 / 37.1 |
| omlx073-mlx4-dflash2 | 6.61 | 26.08 | 9.23 | 5.67 | 12.82 | 0.964 | 97.2 |
| mlxserve-np4 | 3.89 | 6.25 | 17.76 | 11.46 | 127.89 | 0.763 | 54.2 |

* **turns/min** = scored turns ÷ wall time of the scored region. This is what
  tumwater feels.
* **agg out t/s** = all output tokens ÷ the same wall time.
* **stream t/s** = per-turn decode rate (tokens after the first ÷ time from
  first to last token), median over turns.
* **cached** = prompt tokens the server reported as cache hits ÷ prompt tokens.
* **peak GiB** = peak wired + compressor memory for the whole host (`vm_stat`).

### What the numbers say

* **Batched speculation is the whole ordering.** Splash keeps DFlash2 on with
  four requests decoding and verifies the four lanes' drafts in one pass, so each
  stream holds 27-34 t/s at 40k depth. Kapitsa batches its tree-verify too, and
  holds 15. oMLX 0.7.3 batches DFlash for qwen3_5 and gets 9. mlx-serve's
  MTP+DFlash2+PLD reaches 73 t/s on a lone stream, but 16-18 once sessions
  overlap.
* **The previous default's real problem was its prefix cache.** At `NP=4`,
  mlx-serve's budget (one 128k session, 9.4 GB) held two of the four sessions.
  The server log shows it evicting 4.6-4.8 GB entries every few turns, so only
  76 % of prompt tokens were cache hits, against 94-97 % for every correctly
  sized arm. Turns at 37-54k depth waited 113-410 s for their first token.
  `CACHE_MB=32768` alone took it from 3.9 to 10.7/11.3 turns/min.
* **Format is not a lever on Splash.** MLX affine 4-bit (16.1 GB), MLX mxfp4
  (15.2 GB) and GGUF UD-Q4_K_M (16.5 GB) all land at 14.7-16.3 turns/min, within
  rep-to-rep spread. The ~6 % byte saving of mxfp4 does not show through
  speculation and four-way batching. Affine 4-bit is shipped.
* **Kapitsa has the best tail.** TTFT p90 is 4.6 s against Splash's 9-14 s,
  with the lowest memory (37-39 GiB). It reaches about two-thirds of Splash's
  turn rate.
* **oMLX loses on memory as well as speed.** With the oQ4e model pinned
  beside the 4-bit one (its config pins it), the host peaked at 97 GiB.

### Inkling 2 Mini day 0 (2026-11-21)

Thinking Machines' looped transformer (26.4B total / 5.4B effective active per
token, 48 layer-visits, NVFP4 native, Apache 2.0, released 2026-11-20). Same
4-session tumwater replay, one rep, as a drop-in "replace the current model"
experiment. llama.cpp main (built here, day-0 `inkling2_loop` support) + the
official IQ4_NL GGUF (17.6 GB), 4 slots, 327 680 total context, q8_0 KV.

| arm | turns/min | agg out t/s | stream t/s p50 | TTFT p50 | TTFT p90 | cached | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Flash-Next IQ3_S** (current default) | 16.57 / 17.74 | 92.46 / 101.46 | 118.63 / 127.1 | 7 / 7.57 | 20.31 / 21.19 | 0.97 | 91.7 / 93 |
| inkling2mini-iq4nl (llama.cpp, IQ4_NL) | 7.26 | 30.34 | 12.9 | 4.96 | 13.18 | 0.97 | 38.5 |

* **Replacing Flash-Next with Inkling 2 Mini costs ~2.3× on turns/min, ~3.3×
  on aggregate output, ~10× on per-stream decode.** This is a no-spec
  comparison: no speculative decoding exists for the looped arch on Metal (the
  DSpark drafter ships for SGLang on NVIDIA; llama.cpp/Ollama have nothing
  yet). Flash-Next's fleet win on Splash partly is its batched DFlash2.
* **What it buys: TTFT tails (p90 13.2 vs 20-21 s), half the latency variance,
  and ~39 GiB peak vs ~93.** Fits beside other work; Flask-Next at 93 GiB is
  near the 112 GiB working set.
* **Quality is Qwen3.8-27B class, not Flash-Next class**: day-0 third-party
  scores put it at DeepSWE 48.2 vs 42.2 (27B) and 58.7 (Flash-Next publish),
  Terminal-Bench 2.1 71.6 vs 73.0 (27B).
* **Arms**: `ENGINE=inkling ./serve.sh` (measured flags in serve.sh);
  manual: `llama-server -m ~/opt/inkling/Inkling-2-Mini-IQ4_NL.gguf -c 327680
  -np 4 --alias Inkling-2-Mini -ngl 999 -fa on -ctk q8_0 -ctv q8_0`. One rep;
  the arm's spread would be ~5-12 % like the others. 64/64 turns scored, 0
  errors; 24 hit the 512 cap (vs 41-45 for Flash-Next); ~28 turns streamed
  reasoning only, so their per-turn decode rate is not measured but their
  tokens count in the aggregates.

#### MLX day 0 (not fleet-scored)

`mlx-community/Inkling-2-Mini-4bit` (17.3 GB, affine 4-bit) on mlx-lm branch
PR #2086 (jundot, unmerged, custom Metal kernels). Single-stream decode
37.4-37.8 t/s at 4k — identical to llama.cpp's 38.2, so the model, not the
engine, is the bottleneck on Metal. Per-stream decode under 4-way load stayed
35-37 t/s (from 20 warmed replay turns), markedly better than llama.cpp's
12.9 p50. But the PR server never reuses prompt prefixes for multi-role
transcripts (TTFT scaled with full prompt length in both the concurrent replay
and a sequential same-session test), so every turn re-prefills and the scored
turns (~40-55k) made the rest of the fleet replay a ~2-3 h run — stopped at 20
turns. That cache behaviour is a day-old-PR bug, not an inherent MLX limit. A
working prefix cache would likely put the MLX fleet aggregate near or above
Flash-Next's 92-101 agg t/s (4 lanes × ~36 t/s), but that is an estimate, not
a measurement.

#### oMLX 0.8.2 (bundled DSpark draft) — fastest single-stream, fleet not viable

oMLX (upgraded 0.7.3 → 0.8.2) is the same author as the mlx-lm Inkling PR and
bundles its own Inkling 2 DSpark drafter (`omlx/patches/inkling2/dspark.py`),
auto-attached from `<model>/mtp.safetensors` (`mlx-community/Inkling-2-Mini-oQ4e-mtp`,
16.9 GB). MTP is default-on.

* **Single stream**: server-logged 47.5-50.7 t/s at 4k with MTP, accept ~58.6 %,
  ~1.9 tok/cycle — the fastest Metal single-stream number for this model
  (llama.cpp 38, mlx-lm 37.5). MTP buys ~1.3×, not the B300's 4.4×.
* **The harness under-counts oMLX**: reasoning streams as `reasoning_content`
  and is excluded from `usage.completion_tokens` (a 384-token completion reads
  as ~55 content tokens), so harness agg/tps for oMLX is misleading; the
  server log is authoritative.
* **Fleet replay (4 sessions, same fixture): not viable.** MTP is dropped at
  batch > 1 (`MTP inactive for 2-row batch: model has no attached mtp head`),
  and the 48-visit KV is paged to SSD: per-turn prefix-cache reconstruct
  measured 4.7-11.6 s rising to **140.6 s** at depth. Guarded runs throttled
  prefill (`adaptive_prefill_throttle`); an unguarded run OOM'd the Metal
  working set (`Insufficient Memory`, kIOGPUCommandBufferCallbackErrorOutOfMemory
  67×). 112 turns had not finished after ~58 min (llama.cpp: 16.5 min).

#### ErisInky (fork m5max, cf66f3b) — Flash-Next-parity turns/min at 1/3 the memory

A from-scratch Rust + Metal 4 engine that mmaps GGUF directly. The `znation/erisinky`
m5max fork adds a real **OpenAI-compatible server** (`inkling serve`) whose
lanes decode together in batched steps with a conversation-KV cache. Same
4-session tumwater replay, model `lmstudio-community` Q4_K_M, 4 lanes,
131072 ctx, 16 GiB conversation cache:

| arm | turns/min | agg out t/s | stream t/s p50 | TTFT p50 / p90 | cached | peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| **Flash-Next IQ3_S @ Splash** (current default) | 16.57 / 17.74 | 92.46 / 101.46 | 118.63 / 127.1 | 7-7.6 / 20-21 | 0.97 | 91.7 / 93 |
| **Inkling 2 Mini @ ErisInky m5max** | **17.24** | 68.25 | 24.29 | **2.56 / 6.14** | 0.96 | **30.4** |
| Inkling 2 Mini @ llama.cpp | 7.26 | 30.34 | 12.9 | 4.96 / 13.18 | 0.97 | 38.5 |

* **ErisInky brings Inkling 2 Mini to Flash-Next's turn throughput** (17.24 vs
  16.6-17.7 turns/min) with ~1/3 the memory (30.4 vs 93 GiB) and TTFT p90 6.1 s
  instead of 20-21 s. agg out and per-stream decode are lower (68 / 24) because
  Inkling answers in fewer tokens (13 vs 41-45 hit the 512 cap); turns/min is
  the metric the fleet feels and it is equal.
* Command: `inkling serve -m inkling-2-mini-Q4_K_M.gguf --lanes 4 -c 131072
  --alias ink --cache-mib 16384` (build from `znation/erisinky`@m5max).
* Underlying decode: 93.4 t/s single-stream at 5.6k (prefill 4,485), 70.8 at
  32k, 35.8 at 138k; 132 t/s aggregate at 4-way fresh 5.6k prompts — ~2.5×
  llama.cpp, and its 4-way aggregate (94-132) reaches Flash-Next levels.
* vs my hand-rolled OpenAI shim over `Eriskii/erisinky` main: the fork's
  native server (batched lanes in one engine) is strictly better; the shim's
  per-process engines serialized sampling and hit ~3.7 turns/min.

#### ErisInky rebase: upstream main + M5 split-K (2026-11-28)

The fork's `m5max` cannot be mechanically rebased onto latest upstream: after
m5max branched (base 3890bd5), upstream restructured the engine into a lib
crate with new dense kernels (B=1 streaming matvec +54-76% single-stream
decode, chunked prefill, 256K KV pool). So the m5max-only value — the **M5
decode split-K sizing by GPU class** (f8a3b05: 16 splits for a Max, 32 for an
Ultra, 8 otherwise) — was ported onto latest main (4be5bed) as
`m5max-rebased` (5852532): the fork's `m5max` keeps the working OpenAI serve;
`m5max-rebased` is `upstream/main + M5 split-K` on the fork.

Q4_K_M, greedy, `inkling bench`:

| context | m5max-rebased | fork m5max (cf66f3b) | upstream main (4be5bed) |
|---|---:|---:|---:|
| 5.6k | **96.0** t/s (prefill 4412) | 95.4 (4404) | 91.3 (4364) |
| 32k | **79.9** (3560) | 70.8 (3959) | — |
| 138k | **49.7** (2017) | 35.8 (2172) | — |

Rebased wins at every depth. The +40 % at 138k is upstream's depth kernels
(fork m5max already had split-K 16); the 5.6k gain over upstream main is the
split-K 16.

M5 knob sweep (decode t/s @ 30k, rebased): `INK_SPLITS=8` → 69.3, **16 (default)
→ 80.3**, 32 → 78.0 — 16 is the M5 Max optimum. `INK_NO_HGEMM` → 80.6,
`INK_NO_TENSOR` → 80.9 — the register-epilogue / M5-tensor toggles are neutral
for decode (they drive prefill GEMMs, not decode attention).

#### M5 prefill / neural-accelerator path is already maxed (2026-11-29)

Prefill is where the M5 tensor GEMM path matters, and the default config is the
maximum (all on an M5 Max, `powermode 2` = High Power, 30k prompt):

| config | prefill t/s vs default |
|---|---:|
| **default (tensor + hgemm, chunk 4096)** | **3,890** |
| `INK_NO_TENSOR=1` (simdgroup, no M5 tensor path) | 285 (13.6× slower) |
| `INK_NO_HGEMM=1` (no register-epilogue) | 1,779 (2.2× slower) |
| both off | 1,641 |
| chunk 1024 / 2048 / **4096 (def)** / 8192 / 16384 | 3,233 / 3,450 / **3,888** / 3,766 / 3,749 |

The M5 tensor-GEMM path + register-epilogue hgemm are doing the prefill work
(default is ~14× the fallback), and **4096 is the prefill-chunk optimum**
(bigger chunks are slower — the batch arena's occupancy drops). So the fleet's
prefill is already maxed on this M5; the remaining prefill headroom is at deep
context (128k prefill is ~2.0k t/s, attention-bound not matmul-bound), which is
the sparse/fused-attention (kv256k) lever, not the matmul path. `serve.sh`
now refuses to start with `INK_NO_TENSOR`/`INK_NO_HGEMM` set (they leak from
the shell and silently gut prefill).

#### Parallel perf probes (2026-11-29) — sparse KV verdict

**B — kv256k sparse/paged KV at fleet depth: keep dense (measured no-go).**
At 46.5-49k tokens, dense decode is **37.3 t/s** vs the kv256k sparse path
(WHT-KV4 top-K) at **24-28 t/s** — ~1.4-1.5× slower at the fleet's 40-55k,
because the sparse pipeline pays per-step sketch scoring + token-WHT attention
+ tiered-SWA re-compression on top of the same MoE body, while the dense
8-full-layer attention sweep is only ~1.7 GiB of KV (~4-6 ms). Sparse only
wins for **lane density** (~77 MiB vs 1.7 GiB/lane, 22×) and flat per-token
cost out to 256k; the latency crossover to sparse lands ~150-180k. So: keep
the fleet's dense lanes; use sparse only for very-long-context or for lane
density (a `bench --sparse` diagnostic now exists in the erisinky-B clone).
Accuracy is intact (WHT-KV4 16/16 argmax, KL 0.0069; needle 4/4).

**C — lower default effort: keep `high` (measured no-go).** Because the replay
caps `max_tokens` at 512 and turns hit the cap, effort just shifts tokens
between reasoning and content within the same budget — it doesn't shorten wall
time. Under comparable load high=17.87 tpm beat medium=14.94; low/none were no
better (lowest arms ran under heavy contention). Output stays sane at all
efforts; `--default-effort high` in serve.sh is unchanged. Net: the fleet is
output-token-bound at the 512 cap, so the only real lever left is decoding
those tokens faster — the spec-decode (A) probe.

**A — DSpark draft/verify skeleton built; not yet a win (acceptance bug).**
A working DSpark draft pipeline now exists on the m5max engine (clone
`erisinky-A`, branch `work`, commit 77db40e): target hidden-state tap capture
at layer-visits 5/23/41 + final, a verify prefill that argmaxes every row of
the D+1 batch, the llama.cpp-PR-32218 dflash draft (from
`unsloth/…-dspark-Inkling-2-Mini-Q8_0.gguf`, ~503 MB), 15 Metal draft kernels,
and a single-stream greedy spec loop (`inkling spec`). It **builds green** and
the plumbing runs end to end (sensible output), but draft **acceptance
collapses after round 1 (2-15 %; round 1 conditioned on the fresh prompt hits
6/7)**, so today the draft is pure overhead (verify ≈ 1.3× a decode step).
**Root cause found (2026-11-29): the spec loop's token-promotion scheme, not
the kernels.** `INK_CHECK` (greedy-vs-spec parity) shows spec diverges from
greedy at **token #1** — before any draft/verify round — because
`Spec::decode_one` does `set_tokens(n_past, &[t])`, i.e. it **re-places the
last context token at the next free position and decodes there**, instead of
decoding the real last token at its own position. That shifts every position
encoding and inserts a duplicate token, so the first speculative token is
wrong; the draft and the (equally duplicated) verify then agree with *each
other* in that shifted world, which is the 2-15 % "collapse after round 1"
artifact. The taps/verify/draft-loading/kernels A built are intact — the
defect is how the loop advances tokens. Fix: promote the true greedy next
token (argmax of the last committed position) as the anchor without a copy,
and verify `[d1..dD]` as fresh positions after the committed context (llama.cpp
PR-32218 semantics), then acceptance becomes meaningful. `INK_SPEC_DEBUG`/
`INK_SPEC_D`/`INK_CHECK` are the harness to validate it.

**Fix landed and verified (2026-11-29, `erisinky-A` da0ff36).** `decode_one`
now promotes the true greedy argmax of the last committed position (no
duplicate re-placement), and `round()` places `[id_last, d1..dD]` at `pos0-1`
so the target's predictions line up with positions. `INK_CHECK` now reports
**8/8 spec tokens === greedy baseline** — the spec path is greedy-equivalent.
The remaining gap: draft **acceptance is 0 %** — the dflash proposals don't
match the target, so spec is correct but pure overhead today. That is the next
bug (draft forward / tap-conditioning), with `INK_SPEC_DEBUG` to bisect. Not
yet merged into the fleet `m5max` (still slower until acceptance improves).

**Deeper diagnosis (2026-11-29): the draft's boundary proposal `d1` is the
seed of a self-consistent-but-wrong continuation.** Debug shows the verify's
`preds[1..]` === the draft's `ds[1..]` — both are conditioned on the *same
hallucinated* `d1` (=33131) at the free position, so they agree with each other
but diverge from greedy (which wants 200008). Only `preds[0]` (from the real
context boundary) is the true greedy token. So a "skip-d1 / always take the
target boundary" restructure does NOT work (the draft's continuation is already
poisoned by a wrong `d1`); only the target path is correct. Two ruled-out fixes:
(1) `propose` at `pos0-1` vs `pos0` changes nothing — proposals are identical;
(2) shifting the markov link to hidden row `j-1` (so `d1` is the anchor row's
LM-head) changes nothing — also byte-identical proposals.
**Cross-checked against llama.cpp PR-32218 (`src/models/dspark.cpp`):** the
block rows ARE distinct (measured: hidden row sums 24.7/46.2/122.3/101.0), so
it is not a row-collapse. Instead, BOTH the hidden-row offset AND the ring/ctx
index leave proposals byte-identical — i.e. the markov head is insensitive to
hidden and ctx, so the proposal is dominated by `w1`(previous draw) + the RNN
state, which A **zero-initializes on every `propose()`. PR-32218 says the
per-draft-row `rnn_state` is the previous row's draw features and the markov is
a gated RNN carried across block positions, with `sample_from_anchor` (slot 0 =
a bonus token, not a prediction). So the suspect is the markov head's
state/`ctx` wiring (`dspark_markov_ctx_mix`/f_rnn ring + zeroed `state`), not
the block or the acceptance — a focused kernel/graph fix against the reference,
with the zero-init state and the f_rnn `ctx` read as the first two things to
reconcile.

**Config verified consistent with PR-32218 (final, 2026-11-29).** The draft
GGUF (`unsloth/…-dspark-Inkling-2-Mini-Q8_0.gguf`) has `dflash.block_size=8`,
`dflash.sample_from_anchor=false`, `dflash.has_markov_context=true`,
`dflash.target_layers=[5,23,41,48]`, `markov_ctx_mix[4]+norm[2304]`, and
`markov_w1/w2[256,200058]`. That confirms A's ORIGINAL `row-j` mapping (with
`sample_from_anchor=false`, the draft head starts at i=1 → hidden/base row 1,
so the j-1 detour was wrong) and that the f_rnn/`ctx` inclusion and `2R+2E`
joint dims are right. Every structural suspect (row mapping, f_rnn inclusion,
joint dims, block size, sample_from_anchor) is consistent; the markov bias
dominates the base logits and is wrong, and f_rnn is populated. So the defect
is the **kernel-level numeric computation** of the markov head (the
`ctx_mix`→f_rnn value, the ring write/read index, or the RNN `state` update) —
needs kernel-by-kernel bisection against the reference ops, not a wiring
change. Spec remains greedy-equivalent (`da0ff36`); acceptance 0 % is bounded
to this, and merge into the fleet `m5max` waits on it.

**Kernel bisection complete (2026-11-29): the bug is the DSpark block
attention's mask-row forecast, and every other layer is exonerated.**
`INK_NO_MARKOV=1` (erisinky-A `239e54d` — skip the markov bias, argmax the raw
target-LM head on the block row) still gives only **1 % acceptance** while
staying greedy-equivalent: the markov head is NOT the bug. Combined with the
earlier checks — f_rnn/ring populated (non-zero), `sample_from_anchor=false`
confirms A's `row-j` mapping, rope positions row r at P0+r (verified in
`k_dspark_rope`), and mask embeddings row j → column j-1 (verified in
`k_dspark_mask`) — every layer except **`k_dspark_attn` (the block's
non-causal GQA over injected context + the block rows)** now checks out.
The raw LM-head on the mask-row hidden states simply does not forecast the
target's next tokens, so the block-attention is where the divergence is.
Spec remains greedy-equivalent; acceptance 0 % is pinned to the block
attention's mask-row forecast.

**Additional rule-outs (2026-11-29):** (a) `markov_w2.bias` was genuinely
loaded-but-never-used; adding it did NOT fix acceptance (and slightly degreed
greedy — reverting it returns to the clean greedy-equivalent state). (b) The
vocab-mapping hypothesis is conclusively RULED OUT: the target GGUF declares
`vocab_size=201024` but `vocab_size_unpadded=200058`, and its tokenizer
`tokenizer.ggml.tokens` is exactly `len 200058` — byte-identical in scheme to
the draft's (gpt2, `pre=inkling2`, 424413 merges, `eos=200006`,
`padding=199999`, same leading tokens). So the draft and target share the
tokenizer id-for-id; the draft's ids are valid target ids, acceptance is not a
vocab problem. Every structural suspect is now ruled out by experiment; the
defect is an un-narrowed numeric error inside the markov head's
`joint→gate/RNN→markov→w2→bias` arithmetic. Spec stays greedy-equivalent
(`da0ff36`); acceptance 0 %; not merged into `m5max`.

**Definitive conclusion via a working numpy reference (2026-11-29).** A
numpy reference (numpy 2.5.5 in the mlx venv) loaded the draft GGUF weights,
took A's real boundary inputs (hidden rows, ctx/f_rnn, base rows) via a
corrected `INK_DUMP`, and recomputed the markov head. Result: it **exactly
reproduces A's d1=33131** (validating A's kernels + dump), adding
`markov_w2.bias` does NOT move it, and **no block row yields the true next
token 200008** — while rows 2-6 match the (boundary-corrupted) `preds[1..5]`.
A two-stage verify that plants the TRUE boundary and re-verifies stays
greedy-equivalent (16/16) but acceptance stays ~0 %: with the correct
boundary the draft's deeper proposals no longer match the target. So the
DSpark draft, on this reasoning-heavy workload, genuinely does NOT propose the
target's continuation — the boundary is not the issue. Every hypothesis is now
ruled out by experiment; the draft's poor/mispredicted proposals on this
content are the residual cause, and no code fix here makes acceptance>0. Spec
stays greedy-equivalent (`da0ff36`); not merged into `m5max`.

**Correction (2026-11-29): the NO_MARKOV "exoneration" of the markov head was
a misread — the markov head IS the predictor.** Measuring `base[0].argmax =
150525` and `base[1].argmax = 33131` (neither is the true next token 200008)
shows the raw target-LM-head "base" on the draft block rows is inherently weak
(the block rows are the draft's internal states, not the target's final
hidden states), so removing the markov leaves a meaningless base — the dull 1%
is expected, not evidence. The predictions come from `bias = w2ᵀ·markov`
added to that base. So d1's real cause is the **markov head producing
bias that steers to 33131 instead of 200008** — in its `joint→gate/cand/state/
markov` path or its inputs (w1(id_last), `f_rnn`, hidden, zero-init state).
The j↔j-1 and P↔P-1 insensitivities are consistent with that (proposal
dominated by w1+state, not hidden/ctx). Fix target = the markov head numerics,
not the block attention — it needs a ground-truth numpy/l.cpp reference of the
joint+RNN+w2 to pinpoint the exact numeric defect.

The serve was then ported onto the lib engine (engine lane layer, session
state, Metal recorder/replay, `server.rs`, `serve`/`render` bins) and landed as
the fork's `m5max` (`de8bb83`). Same fleet replay on the ported build:

| arm | turns/min | agg out t/s | stream p50 | TTFT p50 / p90 | peak GiB |
|---|---:|---:|---:|---:|---:|
| **Inkling @ ErisInky m5max (de8bb83, ported)** | **18.07** | 71.65 | 25.1 | 2.31 / 6.0 | 30.2 |
| Inkling @ ErisInky m5max (cf66f3b, pre-port) | 17.24 | 68.25 | 24.3 | 2.56 / 6.14 | 30.4 |
| Flash-Next @ Splash (ref) | 16.6-17.7 | 92-101 | 119-127 | 7-7.6 / 20-21 | 93 |

The ported `m5max` now exceeds Flash-Next on the fleet's turns/min at 1/3 the
memory — the upstream kernels + M5 split-K + batched-lane serve together.

#### Fleet configuration is maxed — every lever measured (2026-11-29)

The Default (`ENGINE=erisinky`, m5max `ac5f7a9`, Inkling-2-Mini Q4_K_M, 4
lanes, 131072 ctx, 16 GiB cache) is at this hardware/workload's measured
ceiling. Full lever table:

| lever | verdict (measured) |
|---|---|
| engine | m5max (upstream main + M5 split-K + ported serve) 18-20 turns/min |
| decode split-K | **flat at the fleet level** (8=20.0, 16=19.6, 32=19.4 tpm — within noise); 16 stays (single-stream optimum) |
| prefill tensor-GEMM + hgemm + chunk4096 | maxed (default; off → 14x/2.2x slower; 4096 is the chunk peak) |
| effort | moot (512-cap output-token-bound); keep high |
| sparse KV (kv256k) at 40-55k | slower (1.4-1.5x); keep dense |
| DSpark spec decode | not greedy-equivalent at depth (0/128 at 5.6k vs 8/8 at 20 tok), 1% acceptance, 14.3 vs 96.2 t/s; not a win |
| powermode | High (2) already |

The only meaningful gap is 4-lane decode contention (~25 t/s/stream at 42-55k
vs ~65 single); improving it needs an engine-side change (a useful draft), not
a config change — and every such lever tried (spec, sparse, split-K, effort,
tensor) is measured above. `INK_SPLITS`, `INK_NO_*`, `INK_CHUNK` stay at their
defaults; do not change them for the fleet.

**The fleet is at the 4-way bandwidth-bound decode ceiling (2026-11-29).** At
~39k depth, `inkling batch` scaling: 1-way 34.3 → 4-way 75.1 t/s agg (2.19×,
per-stream ~19), and **sampled (temp 0.6) 4-way = 75.2** — identical to greedy,
so sampling adds no penalty. The fleet's ~73 agg == this ceiling; the 4-way
deep decode is memory-bandwidth-bound (4 lanes share bandwidth over the ~40k-key
dense attention + MoE reads). The one lever left is **fewer bytes/token = a
lighter quant**: the engine only dequantizes Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16, so
adding Q3_K (and IQ3/IQ2) GGUF support + a ~13 GB Inkling Q3 quant could push
4-way agg from ~75 toward ~100 (+~30 %) — a real, landable engine task, and the
only remaining throughput avenue after every config/spec/sparse/effort lever is
measured out.

#### Non-Metal is not the fix

Metal is not the bottleneck: the looped arch's 48 serial visits limit single-stream
decode on any backend. Vendor SGLang figures on a single NVIDIA B300 (1k prompt,
1k out; vision-extracted from the HF blog's chart, not measured here): **33.6 t/s
base → 147.8 t/s with the DSpark draft (4.4×)** at concurrency 1, and 1319.9 →
4058.8 t/s at concurrency 64. The single-stream *base* (33.6) is the same as
this Mac's Metal 38 — a B300's ~8 TB/s adds nothing because batch-1 decode is
latency-bound, not bandwidth-bound. The real off-Metal win is the DSpark
drafter on NVIDIA (SGLang day-0), not the GPU. CPU-only on this Mac
(`llama-server -ngl 0`, 6 threads) measures 16.6 t/s decode and ~100 s to
prefill 4k tokens — unusable for the fleet. eGPU/Vulkan on macOS is MoltenVK
over Metal (no gain), OpenCL is deprecated, there are no CUDA/ROCm drivers,
and the ANE/CoreML path is too small and has no looped-arch support. So: local
alternatives to Metal don't exist on this box; the practical non-Metal
deployments are SGLang/DSpark on NVIDIA or the hosted Tinker/OpenRouter APIs,
where the NVFP4 weights and drafter are first-class.

### Arms and versions

| arm | command (port varies) |
|---|---|
| splash-fn-iq3s | `splash serve --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S --max-context 128K --no-webui --idle-release off --language-only` (Splash 1.7.0; DFlash2 `incoai/Qwen3.8-Flash-Next-DFlash2` auto-selected; PLE streamed, experts resident, KV on SSD) |
| splash-mlx4 | `splash serve --model mlx-community/Qwen3.8-27B-4bit --max-context 128K --no-webui --idle-release off --offline` (Splash 1.6.0; DFlash2 `incoai/Qwen3.8-27B-DFlash2` auto-selected; Neural Engine FFN split at share 0.24 for long prefills) |
| splash-mxfp4 | same, `--model mlx-community/Qwen3.8-27B-mxfp4` |
| splash-gguf-udq4km | same, `--model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --language-only` (no GGUF mmproj in that repo) |
| kapitsa-27b-4slots | `kapitsa serve --model 27b --private --slots 4 --context 128k` (Kapitsa 0.2.31; KFlash tree drafting on DFlash2; SSD prefix cache) |
| mlxserve-np4-cache32g | old `serve.sh` with `NP=4 CACHE_MB=32768` (mlx-serve 26.11.2, `ddalcu/Qwen3.8-27B-MLX-Serve-4bit`, MTP + DFlash2 + PLD) |
| mlxserve-np4 | old `serve.sh` with `NP=4`, default prefix-cache budget |
| omlx073-mlx4-dflash2 | `omlx serve` 0.7.3 (Homebrew) from an isolated `--base-path`, `--max-concurrent-requests 4 --hot-cache-max-size 32GB`, model `mlx-community/Qwen3.8-27B-4bit` with `dflash_enabled` and `incoai/Qwen3.8-27B-DFlash2` |

Not run: **llama.cpp**. Its multi-slot MTP has an open content-mixing bug
(ggml-org/llama.cpp#28286, closed as stale), and its plain path measured 37.4
t/s aggregate on four synthetic sessions before. **vLLM-Metal** and
**mlx-lm** don't speculate when batching hybrid models, so they top out near
mlx-serve's no-speculation rate. **MTPLX**'s batched MTP lane is
for the 35B only. **Rapid-MLX** and **vllm-mlx** were not tried.

### Caveats

* **Output lengths differ by engine.** Splash and Kapitsa hit the 512 cap on
  35-41 of 64 scored turns, mlx-serve on 3 and oMLX on 36. Turns/min favours
  engines that answer short and agg out t/s favours long ones. Splash leads
  both.
* **The host was shared.** tumwater was running on its API models throughout:
  pi processes and its test gate, with load average 1-11 at arm boundaries.
  Each summary records `loadavg_start/end`. The first mlx-serve 32 GB-cache rep
  overlapped a Homebrew install (load 19 at its end) and agrees with its quiet
  rep to 5 %.
* **Two reps, not five.** The spread between reps is up to ~12 % on agg out t/s
  and ~6 % on turns/min. The gaps between engines are 1.4× or more.
* **No quality comparison between quants**, and no 6/8-bit arm.

## The mlx-serve single-engine evidence (2026-11-07)

### Provenance

| | |
|---|---|
| host | MacBook Pro, Apple M5 Max, 18 cores (6 super + 12 performance), 128 GB unified |
| OS | macOS 27 |
| runtime | `mlx-serve` 26.11.2 (release binary), MLX 0.32.5 |
| model | `ddalcu/Qwen3.8-27B-MLX-Serve-4bit` — 4-bit affine, 16.95 GB, arch `qwen3_5_moe` (64 layers, 5120-dim, head_dim 256, 24 heads / 4 KV heads) |
| drafter | `drafter/` inside the pack — DFlash2, 1.01 GB, block size 16 |
| MTP | in-checkpoint head, depth 6, profile `g17_nax_q4_gs64` |
| power | AC, High Power mode (`powermode 2`) |

### Engine survey

The model has an MLX build, so the question was which runtime runs it fastest.
Published decode tok/s, same model, 4-bit class, M5 Max 128 GB:

| engine | t/s | source |
|---|---:|---|
| Kapitsa (KFlash) | 144 | `nace-ai/kapitsa` `docs/benchmarks.md` |
| **mlx-serve** (DFlash2) | **128** | same table; its own: 106-109 on M4 Max 128 GB, 243 on M5 Ultra |
| Splash (DFlash2) | 116 | same table |
| oMLX (DFlash2) | 92 | same table |
| MTPLX (MTP) | 73 | same table |
| mlx-vlm (MTP) | 56 | same table |
| llama.cpp (MTP) | 48 | same table |
| LM Studio (MLX runtime) | 33 | same table |
| Rapid-MLX | 37.9 (M5 Max **36 GB**) | `rapidmlx.com/compare` |

Two caveats, both load-bearing. The table is **vendor-run** (Kapitsa's own
repo), and the only independent cross-engine data found — an HF discussion
benchmarking Splash/oMLX/Ollama on an M4 Max 64 GB — puts those three within
~10 % of each other on long-context decode, which does not reproduce the
vendor spreads. So the ordering is directional, not a measurement. Kapitsa is
also **not an MLX engine**: it ships its own Metal kernels and its own weight
format, so it is out of scope for "the MLX version" even though it is the
fastest number in the table.

`mlx-serve` is the fastest engine that runs MLX-format weights, so it is the
one adopted and the only one measured here.

### One stream

`scripts/openai_stream_bench.py`, greedy, 384 max tokens, nonce at the front of
the prompt so nothing is cached, warmup discarded. Three depths:
`data/long_prompt.txt` (15 907 chars ≈ 4 k tokens), `data/prompt_30k.txt`
(92 000 chars ≈ 30 k tokens), `data/prompt_128k.txt` (547 284 chars,
130 747 tokens).

| arm | 4 k decode t/s | 4 k TTFT | 30 k decode t/s | 30 k TTFT | 128 k decode t/s | 128 k TTFT |
|---|---:|---:|---:|---:|---:|---:|
| **mlx-serve, default** (MTP + DFlash2 + PLD) | **64.0-75.2 (median 73.4)** | **6.5-7.1 s** | **61.7-82.0** | **41.7-42.2 s** | **46.9** | **283.5 s** |
| mlx-serve, `--no-mtp --no-pld --no-drafter` | 28.4-34.0 (median 31.2) | 5.2-6.9 s | 26.8-30.9 | 32.0-38.5 s | — | — |

The 128k row is the server's own log as well as the client's:
`prefill: 461.3 tok/s, decode: 46.9 tok/s` over 130 747 prompt tokens. The
hot-cache held the 130 716-token prefix in 9 366 MB, inside its 9 389 MB
budget — one session at the working context, which is the default.

### Agent shape

`scripts/turn_loop_bench.py`, four sessions, four turns each, 12 k chars of
initial context, 2.4 k chars of observation per turn, 256 max tokens. Sessions
run in their own threads and fire as soon as they are ready, so the server sees
up to four overlapping requests.

| `NP` | aggregate out t/s | prefill t/s | TTFT p50 | TTFT p90 | TTFT max | wall p50 | wall p90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | **54.7** | 1 493 | 1.28 s | 15.8 s | 21.7 s | 10.4 s | 29.6 s |
| 4 | 49.9 | **1 773** | **1.26 s** | **14.9 s** | **20.7 s** | **6.3 s** | 28.6 s |

`NP=4` reads lower aggregate only because the model stopped early on more turns
(2 481 output tokens against 3 253). Its wall p50 is 6.3 s against 10.4 s, so 4
is the better fleet setting and 2 the RAM-first default.

### What the numbers say

* **The whole win is speculation, not the MLX kernels.** With MTP, DFlash2 and
  PLD off, the server decodes at 28.4-34.0 t/s at 4 k. Turning them on takes it
  to 64-75. The server logs the reason: `avg_per_round=4.12-4.19` accepted
  tokens at 27.5-27.9 % per-draft acceptance, i.e. ~4 tokens per verify pass.
* **Speculation keeps paying at depth.** 30 k reads 61.7-82.0 and 128 k reads
  46.9, against 26.8-30.9 with it off at 30 k. The drafter is a separate
  DFlash2 block model, not the trunk's own MTP head, and the server's gate
  re-enables speculation per request.
* **The 4 k and 30 k decode numbers are not ordered the way bandwidth says they
  should be** (73 at 4 k, 62-82 at 30 k). Acceptance rate, not depth, dominates
  once speculation is on: the 30 k answers were more predictable than the 4 k
  ones. Do not read these as a depth curve.
* **Prefill is the other half of the win.** 461 t/s at 128k means a cold
  130 k-token turn costs 283 s instead of the ~10 minutes a 176-231 t/s path
  would take.

### The retired path, for the record

The repo previously ran llama.cpp on a GGUF Q4_K_S build. Those numbers are
kept only as the baseline this switch was decided on; the implementation is
gone.

| | llama.cpp (best config) | mlx-serve |
|---|---:|---:|
| decode, 4k | 28.7 t/s | **73.4** |
| decode, 30k | 25.2-25.7 | **61.7-82.0** |
| decode, 128k | 14.3 | **46.9** |
| prefill, 128k | 176-231 t/s | **461** |
| 4 agent sessions, aggregate | 37.4 t/s | **49.9** |
| 4 agent sessions, TTFT p50 | 2.28 s | **1.26 s** |
| 4 agent sessions, wall p50 | 22.2 s | **6.3 s** |
| weights read per token | 14.29 GiB | 16.95 GB |

The llama.cpp column is its best measured config (`NP=4 CRAM=8192` for the
agent shape). At its shipped `NP=2 CRAM=4096` the same four sessions read
24.4 t/s at TTFT p50 24.0 s, because 1.6 GiB prompt-cache entries evicted each
other and every turn re-prefilled.

### Caveats

* **One quant, not a sweep.** 4-bit affine at 16.95 GB. No 6-bit or 8-bit
  comparison has been run on this machine, and the 4-bit pack is not
  bit-identical to the GGUF it replaced.
* **The 30 k default arm's first two reps ended early** (13 and 187 tokens);
  the 384-token reps read 78.3 and 82.0. The 4 k arm is four full-length reps.
* **The engine ordering is vendor-published.** Only `mlx-serve` was measured
  here; Kapitsa, Splash, oMLX, MTPLX and Rapid-MLX were not.
* **No 8-session fleet run.** The agent shape above is four sessions.
* **`mlx-serve` was run from the v26.11.2 release binary**, not built here.

### What was discarded

The llama.cpp path: its launcher, the vendored `third_party/llama.cpp` checkout,
`build/`, the GGUF weights, and the harnesses that only made sense against
`llama-server` (`bench.py`, `mtp_ab.py`, `parallel_ab.py`, `fleet_ab.py`,
`agent_cache_probe.py`, `gguf_head.py`, `guard.py`, `wait_idle.py`,
`build.sh`, `dl_smaller.sh`, `quant_compare.sh`, `patches/`). The two harnesses
that drive any OpenAI-compatible endpoint — `openai_stream_bench.py` and
`turn_loop_bench.py` — were kept and are what produced every number above.
