## Default is oMLX with Splash M1 (2026-12-28)

Engines compared on one recorded 28-turn coding session (`clean` in
`data/tumwater_replay.json`, 8.5k to 58.7k tokens), one request at a time, up to
256 output tokens a turn, temperature 1.0, 128k context, 4-bit KV, under
`mac_guard.py`. Same UD-IQ1_M weights except where noted. One run per row, so
small differences mean little. Script: `scripts/agent_session_bench.py`.

| engine | total | first wait | later wait p50 / max | read t/s | write t/s | wired peak MiB | free min | swap MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp b13710, `-ncmoe 16` | 1166 s | 93 s | 23.2 / 64.3 s | 71 | 16.5 | 10560 | 17 % | 0 |
| Splash M1 1.9.2 alone, 10 GB | 233 s | 17 s | 3.6 / 9.3 s | 451 | 57.3 | 11810 | 11 % | 0 |
| oMLX 0.8.9 + Splash, 10.74 GiB | 228 s | 17 s | 3.7 / 9.4 s | 448 | 55.6 | 11717 | 12 % | 0 |
| oMLX + Splash, 9 GB, one slot | 254 s | 18 s | 3.8 / 9.5 s | 426 | 50.6 | 11642 | 8 % | 447 |
| **oMLX + Splash, 9 GB, two slots** (default) | **253 s** | 18 s | 3.8 / 9.8 s | 432 | 51.1 | 10852 | 18 % | 0 |

The first six turns only, for the slower arms: llama.cpp 304 s, Splash 67 s,
oMLX's own engine with its 2-bit oQ2h quant 215 s (7 % free memory), llama.cpp
with the DFlash2 draft 410 s. llama.cpp with MTP was killed by the guard on turn
6, at 1028 MiB of swap growth.

Splash always drafts with DFlash2 and has no documented switch to turn it off, so
the write speeds include speculative decoding; llama.cpp's do not.

**Depth, 9 GB, one slot:** a climb to 126,215 tokens recalled 8 of 8 codes,
reading at 454-511 t/s. Wired peak 11,116 MiB, 16 % free, no swap growth.

**Overlap, two slots:**

| case | started after | write t/s |
|---|---:|---:|
| 58.7k conversation alone, cached | 0.8 s | 49.0 |
| the same, with a short request sent 2 s in | 0.5 s | 37.4 |
| that short request | 9.6 s | 52.1 |
| a new 58.3k conversation beside the first | 121.7 s | 37.4 |
| both again, both cached | 0.8 s and 4.1 s | 41.6 and 38.8 |

No guard stop; wired peak 11,060 MiB, 14 % free, no swap growth.

**Change of subject at 100k** (the test described below): 9 of 20 answers named
the documentation, 9 the novel and 2 both, against 6 of 20 right on llama.cpp.
Sorted by keyword. The 127k half was interrupted before it gave an answer.

**The 128k limit.** oMLX sizes Splash as if every expert had to be in memory,
decides 128k cannot fit, and starts it without `--max-context`; Splash then opens
a 1024K context. The launcher `scripts/omlx_setup.py` writes puts the limit back.

## Default is back to 1 × 128k (2026-12-27)

`serve.sh` again starts `-c 131072 -ncmoe 16`, the layout measured under "1 ×
128k" below. It decodes at about 21 t/s at full depth against 12.5 t/s for 256k,
and reads faster. It does not avoid the late subject-change miss described in the
next section, which starts below 128k. 256k was `CTX=262144 NCMOE=20 ./serve.sh`
in that version of the script (commit `7c30cb8`).

## Qwen4-35B-A3B at 1 × 256k (2026-12-26)

Same model and engine as the 128k runs below, with `-c 262144 -ncmoe 20`. The
q4_0 cache doubles to 1.8 GiB, so four more layers' experts leave Metal to pay
for it. AC power, **Low Power Mode off**. Text: *Pride and Prejudice* (174,870
tokens), then the llama.cpp README slices in `data/`.

| prompt tokens | new tokens | prefill t/s | decode t/s | recall | step time |
|---:|---:|---:|---:|---:|---:|
| 7,824 | 7,824 | 72.0 | 15.6 | 1/1 | 113 s |
| 63,814 | 55,918 | 62.8 | 11.1 | 2/2 | 898 s |
| 127,816 | 63,916 | 85.2 | 16.1 | 3/3 | 757 s |
| 191,818 | 63,889 | 57.0 | 12.5 | 4/4 | 1132 s |
| **257,820** | 65,863 | 42.1 | 12.5 | **5/5** | 1577 s |

Guard: no violation, wired peak 11,430 MiB, swap +0.8 MiB, free memory never
below 13 %, worst stall 30 ms, 1.3 TB read from the SSD. macOS was quiet (other
wired memory 1.5-2.2 GiB), so the 4.6 GiB spikes seen below were not exercised.

### Following a change of subject

In the climb above, the text switches from the novel to llama.cpp documentation
16k tokens before the end of the 4th message, and the 5th is all documentation.
Asked to describe the latest text, the model described the end of the novel both
times. That was one answer per step at temperature 0, so the switch was repeated
with 5 to 20 independent answers per case, most of them at temperature 1.0.
Records: `results/qwen4_topic_switch.jsonl`.

| last message | prompt tokens | right |
|---|---:|---:|
| 36k novel, then 16k docs | 60,752 | 5/5 |
| 47k novel, then 16k docs, after three short turns | 72,203 | 5/5 (one also named the novel) |
| **the same message, after three longer turns** | **100,148** | **6/20** (2 more mentioned the docs) |
| **the same message, after three longer turns** | **127,140** | **5/20** (4 more mentioned the docs) |
| **the same message, in the climb** | **191,818** | **0/5** |
| 66k docs | 126,676 | 13/14 |
| 66k docs, after a wrong answer was inserted | 126,699 | 12/14 |
| 66k docs, in the climb (after its own wrong answer) | 257,820 | 13/14 |

* **The late switch is lost somewhere between 72k and 100k.** Same message, same
  number of turns before it. 72k rests on 5 answers, so it is not proof of a safe
  depth. 100k, 127k and 192k are too close to tell apart with these counts. Deeper
  conversations also hold more of the novel, which was not separated from depth.
* **Rewording did not fix it.** "Describe the latest text in one sentence", without
  the question about shelf numbers, was right 3 of 5 times at 100k and 1 of 5 at
  127k. One of the 20 answers at 127k refused the question.
* **The miss at 258k was mostly a repeated mistake.** All four misses on the
  all-docs message repeat the model's previous answer, three of them at
  temperature 0. `serve.sh` defaults to 1.0.

## Qwen4-35B-A3B at 1 × 128k (2026-12-25)

Unsloth UD-IQ1_M (10.8 GB of weights plus an 11.5 GB n-gram table read from the
SSD), llama.cpp b13710, `-ub 256`, under `scripts/mac_guard.py` with its default
limits. AC power, **Low Power Mode off**. Each arm grows one conversation over
*Pride and Prejudice* to about 8k, 32k, 64k, 96k and 127k tokens and asks for a
number hidden in each part. Records: `results/qwen4_128k.jsonl`.

| KV cache | `-ncmoe` | reached | prefill t/s | decode t/s | recall | ended by |
|---|---:|---:|---:|---:|---:|---|
| q8_0 in an SSD file | 4 | 126.8k | 236 → 35 | 23.7 → **0.17** | not scored | completed, unusable at depth |
| q4_0 on Metal | 4 | 95.8k | 194-210 | 26-28 | not scored | guard at ~98k: wired 13,435 MiB |
| q4_0 on Metal | 12 | 63.8k | 107-130 | 24.4 → 14.6 | 3/3 | guard at ~64k: wired 13,333 MiB |
| **q4_0 on Metal** | **16** | **126.8k** | 52-185 | 12.6-22.7 | **5/5** | completed |

* **Both guard stops came from macOS.** The server's Metal memory stayed flat;
  wired memory outside it swung between 1.7 and 4.6 GiB, most likely Apple's
  on-device AI services. `-ncmoe 16` holds about 8 GiB on Metal, which leaves
  room for that.
* **The arms did not run under equal conditions.** The `-ncmoe 4` arm ran while
  macOS was mostly quiet, 12 and 16 while it was busy, so the speeds do not
  isolate the cost of `-ncmoe`.
* **KV in an SSD file (`--kv-offload-dir`) thrashes at depth:** 513 GB read over
  the run, and 0.17 t/s decode at 127k.
* **A fresh start reads slowly even on a quiet Mac:** 29,806 tokens at 79 t/s,
  between 49 and 117 t/s along the way.
* **Recall was not scored in the first two arms** because the question was badly
  worded; it was fixed before the last two.
* **Two slots need `-sps 0.5`.** At llama.cpp's default 0.1, a 35-token side
  request matched the long conversation's slot on template text alone (0.457) and
  evicted it.

## 64k/slot is mandatory; default is 2 × 64k q8 after replay (2026-12-01)

Tumwater requires **at least 64k context per slot**. Configs with less context
are no longer candidates, no matter how fast they decode. In particular the
erisinky four-lane quad path is **4 × 16k** and is excluded from the default.

### Tumwater replay

Fixture extracted from `~/tumwater/.tumwater/sessions`: 4 sessions, 12 warm
turns, 4 scored turns, `max_out=128`, median scored prompt 36.3k, cached prefix
97.5-97.9 %. The full 16-turn replay takes hours at this depth, so the scored
window was shortened; the first 12 turns still run at real depth.

| arm | sessions | agg out t/s | stream t/s p50 | TTFT p50 | TTFT p90 | turns/min | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2 × 64k, q8_0, ub64 (default)** | 2 | **4.00** | **7.54** | 46.4 s | 54.7 s | **2.21** | **14.2** |
| 3 × 64k, q4_0, ub128 | 3 | 3.44 | 1.96 | 35.9 s | 66.3 s | 2.12 | 15.1 |

The 3-slot arm has lower TTFT because one more request runs concurrently, but
its decode collapses at 36k depth: peak wired+compressed memory is 15.1 GiB on
a 16 GB machine, leaving no headroom. On turns/min and total output the 2-slot
q8 arm wins even with one fewer resident session. Full summaries and per-turn
records: `results/tumwater_replay_default.jsonl`.

A four-session replay against the 3-slot server was aborted after 13 minutes:
the fourth session repeatedly evicted the others' cached prefixes and was not a
usable throughput measurement. The replay used three sessions because that is
the 3-slot server's max residency; the 4-session fleet cannot be resident at
64k/slot on this machine.

### Warm 4k shallow reference

| arm | slots × ctx | KV | aggregate | per stream | cold 4k TTFT | warm TTFT |
|---|---|---:|---:|---:|---:|---:|
| 3 slots | 3 × 64k | q4_0 | 22.65–23.31 t/s | 7.50–7.77 t/s | 48.4-48.6 s (3 at once) | 0.79-0.92 s |
| **2 slots (default)** | **2 × 64k** | **q8_0** | **19.41 t/s** | **9.6 t/s** | 165.4 s | 1.03 s |
| 2 slots | 2 × 64k | q4_0 | 18.66 t/s | 9.3 t/s | 136.1 s | 0.54 s |
| 1 slot | 1 × 64k | q8_0 | 14.1 t/s | 14.1 t/s | 67 s | 0.34 s |

The 3-slot shallow number is why the first selection was wrong: it benches
faster when every prompt is 4k, then loses badly when prompts reach 36k.

Rejected by the fit test:

| arm | result |
|---|---|
| 3 × 64k, q8_0 KV | Metal OOM during decode |
| 4 × 64k, q4_0 KV | Metal OOM during decode |
| 2 × 64k, q8_0 KV, ub128 | Metal OOM at allocation |
| erisinky quad, 4 × 16k | fast (29-32 t/s aggregate) but **fails the 64k/slot requirement** |

The shipped default is the 2-slot flags:
`-c 131072 -np 2 -ub 64 -b 2048 -ngl 999 -fa on -ctk q8_0 -ctv q8_0
-cram 0 -ctxcp 1 --no-cache-idle-slots`. The 3-slot experiment uses
`NP=3 KV=q4_0 UB=128`.

The earlier six-feature sweep was measured at 4 × 16k. Those numbers remain
useful as engine experiments, but **none of those configs is eligible for the
tumwater default** after the 64k/slot requirement.

## Six-feature M1 optimization sweep (2026-11-30)

Six isolated experiments were implemented in parallel and merged behind
default-off flags in `erisinky@cf4513b`. The authoritative serial grid on the
**16k quad shape** found no feature that beats that shape's baseline outside
noise. This shape is not eligible for tumwater.

Quad decode, four identical 5.6k prompts, 16 greedy tokens, `INK_CHUNK=512`:

| arm | flag(s) | aggregate t/s | four-token step | K/V |
|---|---|---:|---:|---:|
| **baseline** | none | **29.14** (median of 29.14/28.39/29.42) | 146.4 ms | 2 688 MiB |
| depth-aware attention | `INK_ATTN_DEPTH=1` | 28.97 (median of 29.60/28.41/28.97) | 144.1-150.2 ms | 2 688 MiB |
| KV8 | `--kv8` | 29.06 | 146.8 ms | 1 344 MiB |
| four-row MoE | `INK_VERIFY4=1 INK_GEMM4=1 INK_MOE4=1` | 28.17 | 151.5 ms | 2 688 MiB |
| Q2_0 GU model | `Inkling-2-Mini-M1-Q20-Q20.gguf` | 21.7 at 1k | 196.6 ms | 1 664 MiB |

At 1k prompts the same arms were 30.9, 30.8, 30.7, 30.8 and 21.7 t/s. The
quantized Q2_0 gate-up model is 7.4% smaller but **30% slower**; the four-row
MoE is exact (`pfcheck` 176-181 ms vs 139-144 ms pair) but remains slower than
two pair passes.

Other results:

* **Attention:** a fused last-split combine was implemented but was
  nondeterministic across threadgroups and was dropped. Depth-aware split-K is
  exact and sometimes ~1.6% faster, but the repeat grid shows no reliable win.
* **KV8:** exactness is not promised; decode is equal at 5.6k and 13.5k. It
  halves K/V memory (2 688 → 1 344 MiB for four lanes) and is a capacity lever,
  not a speed lever. `serve_quad.sh` now passes `KV8=1` as `--kv8`.
* **Adaptive prefill:** `INK_PREFILL_ADAPT=1` cannot raise the single-lane
  chunk above 512 within the 11.84 GiB Metal working set on this 16 GB host.
  A 7 268-token prefill measured 40.35 s baseline vs 40.26 s adaptive.
* **Speculation:** `INK_SPEC2=1` verifies two tokens with decode-shaped kernels.
  It is byte-identical, including the rejected-draft rollback path, but measured
  23.34 vs 25.20 t/s at 2.7k (0.85 accepted drafts/check) and 23.73 vs 23.84 at
  5.6k. It loses; leave it off.
* **Four-row MoE:** the previously inexact kernel was made exact by hoisting
  `simd_sum` out of `lane==0` and using a `4*TOPK*FF` activation stride. The
  176/181 ms pfcheck times are slower than the pair path, so it remains
  `INK_MOE4`-gated.

Conclusion for the **16k experiment shape**: the existing default was best; the
six features are committed and selectable for further kernel work, but none is
a net decode or prefill win on this M1 Pro. That shape is not eligible for
tumwater; the shipped default is now the 3 × 64k q4 configuration above.


## Correct 64k result on M1 (2026-11-29)

The M1 default is now the **pipelined decode-step path**, not the old
prefill-per-token hybrid: q1 attention over the persistent K/V ring, separate
top-k, and the batched loop controllers (`k_ctrl_apply_b`). No env flags are
required. `INK_STEP_DECODE=0` restores the old path.

Two real bugs had kept this path from being usable on M1:

* `k_kvprep_b` wrote ring K/V at the absolute position instead of `pos % cap`;
  q1 read the ring modulo `cap`. Correct for the first 1024 tokens, wrong after.
* the decode controller used `k_ctrl_apply` with raw 64-wide gain/forget
  outputs. Replacing it with the same batched controller path the prefill uses
  (`k_ctrl_apply_b`, all jobs in one dispatch) fixed the first loop pass.
* the controller projections were still on the M1 `k_gemm_t` fallback. Moving
  the down/gain/forget projections to the G1 matvec (`k_mv`) took the same
  output from 13.0 to 16.2 t/s; controllers fell from ~18 ms to ~3 ms/token.

```sh
ERISINKY_DIR=$HOME/opt/erisinky ./scripts/build_erisinky_m1.sh
head -c 186000 data/prompt_100k.txt > /tmp/p64.txt
$HOME/opt/erisinky/target/release/inkling run --greedy \
  -m $HOME/opt/inkling/Inkling-2-Mini-M1-Q2K-Q20.gguf \
  -c 65536 -f /tmp/p64.txt -n 16
```

Verified at **65,516 tokens**: coherent greedy continuation:

```text
!pipinstall.py
!pip install ipywidgets
!pip ...
```

Controlled 3 x 24-token runs at 64k, same host and prompt:

| path | decode t/s |
|---|---:|
| old prefill-per-token (`INK_STEP_DECODE=0`) | 11.56-11.89 (median 11.6) |
| decode-step, controllers on `k_gemm_t` | 13.03-13.11 (median 13.05) |
| controllers on G1 `k_mv` (pre-parallel baseline) | 15.96-16.40 (median 16.2) |
| **integrated default (attention + MoE down + snapshot)** | **16.75-17.06 (median 16.9)** |

That is **+39% over the old path**. At 5.6k the same path is **22.2 t/s**
(old 15.0); at short context **26.4 t/s**. Greedy output is byte-identical
between the old and new paths: 24 tokens at 64k, 16 tokens at 5.6k. The fix
does not change the model: 3 loop passes, exact q1 attention.

Skip-mask profile of the 16.2 t/s path at 64k (24 tokens): attention+combine
~19 ms, MoE ~18 ms, qkv ~5.5 ms, controllers ~3 ms, wo ~2.8 ms, lm_head ~2.4 ms,
kvprep ~0.3 ms. Attention and MoE are the remaining 60% of the step.

### Quad: four lanes on M1 (2026-11-29)

`m1-latest@aa02513` adds `inkling quad`: four sequences decoded together, one
model, shared dense weights. The MoE unions experts **inside each pair of
rows** (two weight reads serve four rows). The four-row union kernel was
built and then dropped: it was slower (20.5 vs 30.5 t/s at 1k) and not exact.

All runs on the M1 above, one process at a time, `--greedy`, Q2K-Q20 8.2 GiB.

| shape | aggregate | per stream | prefill | K/V, four | exact? |
|---|---:|---:|---:|---:|---|
| 4 × 1k, ctx 8k | **30.60 t/s** | 7.65 | 48.2 s | 1 664 MiB | all four = single |
| 4 × 5.6k, ctx 16k | **31.84 t/s** | 7.96 | 118.3 s | 2 688 MiB | all four = single |
| single, 5.6k, ctx 16k | 24.11 t/s | 24.11 | 29.6 s | 350 MiB | reference |
| single, 1k | 25.18 t/s | 25.18 | 12.1 s | 240 MiB | reference |
| duo, 2 × 1k | 29.75 t/s | 14.88 | 24.1 s | 832 MiB | both = single |

Against the llama.cpp fleet shape (4 × 16k, 25.4 t/s aggregate), quad is
**+25%**. Against duo at the same 5.6k depth (25.2 t/s), **+26%**. The 143 ms
four-token step is the cost of reading the dense weights once for four rows
plus two MoE expert reads; the GPU is not saturated by attention at this depth.

Three limits:

* **16k is context capacity, not tested depth.** Four 5.6k prompts use 2.7 GiB
  of K/V; four full 16k prompts scale to ~7.7 GiB and do not fit beside the
  8.2 GiB of weights (12.7 GiB Metal working set).
* **`INK_CHUNK=512` for prefill.** 1024-token chunks OOM immediately at four
  16k contexts (insufficient memory in the command buffer); 512 costs prefill
  throughput (118 s for 22.6k tokens).
* **Prompt cache only on a full cached prefix.** Lane affinity reuses a lane
  when its entire cached prompt is a prefix of the new one; otherwise that
  lane's conv state is cleared and the prompt is prefilled in full.

### OpenAI four-lane server (2026-11-29)

`m1-latest` now has `inkling serve`: `POST /v1/chat/completions` (streamed or
not), `GET /v1/models`, `/health`. It renders the Inkling chat template and
parses `reasoning_content`, `content`, and OpenAI `tool_calls`; each request
gets its own lane and 16k context. The server thread owns the GPU.

Verified over HTTP on this M1, Q2K-Q20, `-c 16384`:

| check | result |
|---|---|
| four short prompts | one batch, `batch 4.0`, all four complete, 3.4 s |
| four 5.6k prompts | one batch, all four complete in **118.5 s**; prefill ~29.5 s/lane, K/V 2.7 GiB |
| two 5.6k prompts staggered by 2 s | second prefills while the first is active; both complete in **61 s** |
| six short prompts | four run, then two; all complete |
| single 18-token prompt | **15.6 tok/s** decode |
| tool call | `finish_reason: tool_calls`, `{"city":"Paris"}` |
| SSE | `reasoning_content` and `content` deltas, final usage chunk |

### Prompt cache and lane affinity (2026-11-30)

Each lane keeps its K/V and takes a GPU snapshot of its conv state at the end
of a prompt. The snapshot copy is encoded **inside the same command buffer as
the last prefill chunk**; a separate blit or host read poisoned the next full
prefill (69–133 s stalls). A later request that starts with the lane's entire
cached prompt restores the conv state and prefills only the suffix. Lane
affinity chooses the free lane with that complete cached prefix; otherwise it
falls back to LRU and a full prefill.

Measured on the final build:

| check | result |
|---|---|
| 5.6k prompt, fresh | 28.0 s prefill, `cached_tokens: 0` |
| same conversation, cached | **0.8 s prefill**, `cached_tokens: 5271`, identical output |
| four lanes, first turn | 3.4 s |
| four lanes, second turn | **2.6 s**, all four `cached_tokens: 19` |

The K/V prefix stays in the lane; only the conv-state snapshot is copied to a
per-lane GPU buffer (about 3.8 MB each), so the cache does not double K/V
memory. Cache hits require the new prompt to contain the old prompt as a
prefix; a divergent or shorter prompt is a full prefill.

The server is continuous: a new request takes a free lane while the others are
decoding. Prefill is serialized on the one GPU, so it pauses the active batch;
the batch then resumes with the new lane included. There is no engine reset and
no request waits for a batch boundary.

Two false starts were measured and removed. Zeroing the atomic completion
counters before a prefill that followed a decode step stalled one 512-token
prefill chunk for ~100 s. Zeroing the whole K/V cache for a lane before its
prefill stalled one chunk for ~69 s (Metal page fault/reclaim on 16 GB). The
final path clears only that lane's conv state and relies on the new prefill to
overwrite its K/V; the same 5.6k prefill then runs in ~29.5 s.

Run it with `scripts/serve_quad.sh`, or `ENGINE=erisinky ./serve.sh`. `serve.sh`
without `ENGINE=erisinky` remains the 64k llama.cpp server.

### MoE prefill: what the M1 ceiling is (2026-11-30)

At the server's 512-token prefill chunk, the MoE kernels are 63% of prefill:
`moe_gu` 1.02 s, `moe_down` 0.52 s, total chunk 2.46 s. The production path is
`k_moe_gemm_t`: a MetalPerformancePrimitives tensor op with a 64-row x
32-token tile and four simdgroups (the M1 layout check disables `hgemm`, not
the tensor op itself). It sustains **~2.0-2.1 TFLOP/s**; at chunk 512 every
expert has ~32 assignments, so that is one full tile per expert.

Tested and rejected, each against the 245.8 tok/s single-stream prefill
baseline:

| change | result |
|---|---|
| 128-row tensor tile, 8 simdgroups | 233.0 tok/s |
| same 64x32 tile, 8 simdgroups | 237.5 tok/s |
| double-buffered weights + gathered half input | 240.4 tok/s |
| trim tensor op to `cnt` tokens | 231.6 tok/s |
| pad shared weight rows | 240.1 tok/s |
| pad shared input rows | 237.7 tok/s |
| pad both rows | corrupt output |

The common constraint is the tile shape. Larger chunks raise tok/s
(4096-token chunk: 245.8 tok/s vs 188.4 at 512) but four-lane prefill still
OOMs at 768 or 1024 tokens per command buffer. A local tile tweak does not
beat 2.1 TFLOP/s here; the next real lever is batching MoE across the four
lanes' chunk-512 prefills, or a hand-written simdgroup kernel with a larger
effective token tile.

### Prefix cache and single-lane decode (2026-11-30)

Two server-path fixes on top of `m1-latest`. They are engine changes; the
production quad server now reuses exact prefix states and avoids the four-row
decode when only one lane is busy.

**Single active lane.** The server always encoded `encode_step4`, so one
request paid for four attention/controller rows. A sequence-aware single-row
`encode_step4`-equivalent path (`encode_step_seq`, using that lane's K/V, conv
state and logits) takes the same 4k-token prompt from **6.8 to 24.0 t/s**. Four
cold concurrent identical requests still decode byte-identically.

**Prefix cache.** The old cache kept one conv-state snapshot per lane and only
matched when the lane's entire cached prompt was a prefix. The new server keeps
two checkpoints per lane: the shared system-prompt boundary and the end of the
prompt. The 160 MiB sliding-window ring is shared by `Arc` when a lane copies
the same checkpoint. A checkpoint is the recurrent conv
state **and the 1024-key sliding-window ring**. Full-attention K/V for the
prefix is copied row-for-row from the source lane (SWA slots are skipped), and
the ring is restored; the suffix prefill overwrites later K/V. The system
boundary is found by rendering the leading system/tools/effort prompt
separately.

Measured on this M1, Q2K-Q20, 16k context, same 3.2k-token system prompt:

| case | before | after |
|---|---:|---:|
| first request, cold | 17.3 s | 17.3 s |
| new conversation, same system prefix | 17.3 s | **0.8 s** |
| same conversation, repeated/cached | 16.7 s prefill | **0.5-0.7 s prefill** |
| four concurrent, same system | four full prefills | **0.5-1.2 s** each, identical output |

The SWA ring is not optional: with a conv-state-only checkpoint, cached output
diverged after position 1024 even though the system bytes matched. Four cached
lanes now produce the same bytes as a cold request. Checkpoints are capped at
two per lane (the shared system prefix is kept preferentially); a third
checkpoint would already be 320 MiB/lane of CPU-side ring copies.

### Two-row decode and cheaper prefix copies (2026-11-30)

The server now dispatches by active lane count: one lane uses `encode_step_seq`,
two lanes use a sequence-aware `encode_step2_seqs` (dense weights read once,
two-row attention and pair-union MoE; the two parked rows are not computed),
and three/four use `encode_step4`.

Two cached 3.2k-token-context streams, 32 output tokens each, same host:

| path | wall | per-stream decode | aggregate |
|---|---:|---:|---:|
| four-row step with two active (`INK_STEP4_TWO=1`) | 6.01 s | 5.9 / 6.8 t/s | 12.7 t/s |
| two-row step | **4.82 s** | **7.8 / 11.1 t/s** | **18.9 t/s** |

That is **+49% aggregate decode** and **20% less wall time**; cold-vs-cached and
two-concurrent outputs are byte-identical. A previous two-active run took 79.7 s
because cross-lane cache reuse copied the entire K/V buffer and zeroed its tail.
The cache now copies only the full-attention prefix rows and restores the SWA
ring; lane-1 cached prefill fell from 66 s to ~1 s.

Four active lanes stay on `encode_step4`: there are no parked rows to remove and
dense weights are already read once. Further four-lane gains need speculation
or a different expert/attention kernel, not row selection.

### N-gram speculation check (2026-11-30)

The engine already has an `ngram_draft` prompt-lookup path behind `INK_SPEC`;
it drafts up to four tokens from the longest repeated suffix and verifies them
with one batched prefill. On this M1 it is a loss:

| case | acceptance | baseline decode | `INK_SPEC` decode |
|---|---:|---:|---:|
| code prompt, 64 tok | 14/24 drafts | 27.1 t/s | 14.3 t/s |
| 5.6k prose prompt, 32 tok | 1/7 drafts | 24.2 t/s | 12.0 t/s |

The verifier is the problem. `inkling vcost` at 4k context:

| batched verify | GPU time | decode steps |
|---|---:|---:|
| decode step | 36.2 ms | 1.0 |
| T=1 prefill | 58.0 ms | 1.60 |
| T=2 | 210.0 ms | 5.81 |
| T=4 | 287.3 ms | 7.95 |
| T=16 | 431.2 ms | 11.80 |

A two-token verification costs almost six decode steps, so even the 58%
acceptance code case cannot pay for itself. Enabling `INK_SPEC` in the fast
server would make it slower. N-gram speculation needs a custom 2-4 token verify
kernel (roughly one step per check), not the existing prefill path. Not shipped.

### N-gram acceptance on recorded tumwater turns (2026-11-30)

Extracted 16 real tumwater sessions (18 requests each, 272 assistant turns,
45,442 rendered output tokens) and replayed the same n-gram drafter over the
tokenized history (prompt + generated). Checks only happen when the drafter
returns a non-empty suffix; otherwise one normal decode step is taken.

| draft depth | checks | fallback steps | accepted draft/check | accepted total/check | p10/p50/p90 per turn |
|---:|---:|---:|---:|---:|---:|
| 2 | 16,477 | 8,126 | 1.27 | 2.27 | 2.03 / 2.32 / 2.62 |
| 3 | 13,998 | 8,126 | 1.67 | 2.67 | 2.31 / 2.79 / 3.30 |
| 4 | 12,552 | 8,126 | **1.98** | **2.98** | **2.50 / 3.13 / 3.84** |

D=4 acceptance histogram: `q=0` 4,294; `q=1` 1,702; `q=2` 1,146;
`q=3` 758; **`q=4` 4,652**.

For a verifier costing `C` decode steps and one check plus fallback steps:

```
speedup = 45,442 / (8,126 + 12,552*C)
C=2.0 -> 1.37x    C=2.5 -> 1.15x    C=3.0 -> 0.99x
```

So a **four-token** verifier is the only useful target: it must cost below
three decode steps, and ~2 steps to get a meaningful win. Two-token
verification cannot win (its best possible yield is 2.27 tokens/check, while the
existing T=2 verifier is 5.8 steps). The existing prefill T=4 is 7.95 steps;
this is the kernel target.

Caveat: outputs are recorded tumwater text tokenized with the Inkling
tokenizer and chat template, not fresh Inkling samples. The replay fixture's
context edits and tool-call rendering are applied. This is an acceptance
estimate, not a measured end-to-end speculative run.

### Four-token expert union on real drafts (2026-11-30)

The T=4 verifier reads a union of the four tokens' routed experts. Measured by
teacher-forcing the recorded output tokens through the decode path and reading
`eng.routes()` after every token. Eight real turns, prompt trimmed to 1,024
tokens for the routing probe, 195 four-token blocks:

| per layer | union experts |
|---|---:|
| mean | **19.94** |
| p10 | 17.94 |
| p50 | **19.96** |
| p90 | 21.94 |

A single decode token routes to 8 experts, so T=4 MoE weight traffic is
**~2.5×** one decode step's. Random independent TOPK=8/128 would be ~29 experts;
the drafts share substantially, but not enough to make the MoE free.

The D=3/T=4 acceptance is 2.67 tokens/check (p50 2.79), so a verifier must stay
under ~2.7 steps. MoE alone consumes ~2.5× its decode share; the remaining
dense/attention/controller budget is tight but not yet ruled out. This is the
input for the dedicated kernel, not proof it wins.

Measurement caveat: prompt truncated to 1,024 tokens; union measured on the
recorded outputs, not fresh Inkling samples.

### T=4 verifier prototype (2026-11-30)

An experimental `INK_VERIFY4` path replaces the four-token prefill MoE with two
exact two-row unions and raw down outputs followed by the ordinary prefill
post-conv/state epilogue. It is not enabled by default and is not a production
speculative path.

| four-token prefill | GPU time | decode steps |
|---|---:|---:|
| ordinary T4 prefill | 292.5 ms | 8.1 |
| `INK_VERIFY4` pair-union MoE | **172.0 ms** | **4.8** |
| same, skip MoE classes | 103.5 ms | 2.9 |
| same, skip qkv/wo/router/ctrl | 101.3 ms | 2.8 |

The pair-MoE prototype is exact on a 32-token raw probe (byte-identical output),
but still costs **4.8 decode steps**. The T4/D=3 acceptance target is ~2.7
tokens/check, so it cannot pay for itself. MoE is 69 ms and dense/attention is
the other ~103 ms; even a free MoE would be at the threshold. A dedicated dense
kernel is necessary before this can be reconsidered, and the two-row union
traffic is already above the measured four-token union.

The four-row MoE is now exact. The bugs were: `simd_sum` reductions were
inside `if (lane==0)` in `k_moe_gu4` (only lane 0 was reduced), the four-row
activation stride was `TOPK*FF` instead of `4*TOPK*FF` (row collisions for
unions larger than 8), and the batch arena lacked a dedicated `v4act` region.
After fixing those plus the type-10/42 GU dispatch, a 32-token raw probe is
byte-identical between the four-row and pair paths. Four-row is not faster
(173 ms vs 143 ms for the pair path), so it remains env-gated behind
`INK_MOE4`; the pair path is still the preferred exact path.

### Parallel optimization slices (2026-11-29)### Parallel optimization slices (2026-11-29)### Parallel optimization slices (2026-11-29)### Parallel optimization slices (2026-11-29)### Parallel optimization slices (2026-11-29)### Parallel optimization slices (2026-11-29)

Seven isolated worktrees were run in parallel from baseline `3a39b4e`. The
integrated `main` is `eb263c0`; the other branches remain separate.

| slice | branch | result | exact? |
|---|---|---|---|
| attention | `opt/t2` `3f08648` | SWA decode uses 8 splits instead of 32: attention+combine 18.9 → 16.4 ms | yes |
| MoE | `opt/t1` `f972d3a` | `k_moe_down` 48.7 → 58.7 GB/s in isolation; end-to-end inside noise | yes |
| pass 3 | `opt/t5` `fd9e8c4` | `INK_PASS3_LAYERS=12,13,14,15,16,17`: 18.85 t/s, quality loss (42/61 argmax, KL p50 0.21) | no, by design |
| snapshot | `opt/t7` `7d3f235` | 2213 MiB snapshot; save 1.0 s, restore 0.51–0.64 s | yes |
| batching | `m1-latest` `414724c` | `inkling duo`: union-expert MoE default, **29.4 vs 26.4 t/s** at 2×32k and **29.2 vs 26.6** at 1k; two-row attention + vectorized type-42 dual down, exact; 2×64k/48k OOM | yes |
| quad | `m1-latest` `aa02513` | `inkling quad`: four lanes, pair-union MoE, **30.6 t/s** at 4×1k and **31.8 t/s** at 4×5.6k in 16k ctx vs 25.2 duo; 2.7 GiB K/V; prefill 512-chunk only; four-row union dropped (20.5, not exact) | yes |
| dense | `opt/t6` `9c8afed` | vectorized Q4_K/Q6_K; no measured gain | yes |
| DSpark | `opt/t4` `b29dad5` | loads mainline draft, verify exact, **0/18 acceptance**, 4.16 t/s | target exact, no win |

Integrated default at 64k: **16.75–17.06 t/s** (A/B baseline 15.92–16.11),
5.6k **23.6 t/s**, short **27.5 t/s**, all byte-identical to baseline.
`--kv-save/--kv-load` restores a 64k session in **0.51 s**; `INK_PASS3_LAYERS`
is the optional quality/speed knob. The duo branch is reproducible with
`patches/erisinky-duo.patch` on base `3890bd5`.

The earlier 8.38 vs 11.39 gap was the matvec default: `INK_MV_G1` is tested for
presence, so `INK_MV_G1=0` actually enables the G1 path. M1 now enables G1 by
default when `hgemm == false`. This is the correct M1 result; the B1
`Kv256kPool` path remains experimental and incorrect past the loaded prefix.

# RESULTS — Apple M1 Pro, 16 GB (and M5 Max history)

Measured evidence for this repo. The first section is this branch's machine,
2026-11-24. Everything after it is the M5 Max 128 GB branch's evidence, kept
for history and not valid for this hardware.

## M1 Pro 16 GB — Inkling 2 Mini (2026-11-24)

Machine: Apple M1 Pro, 8 performance + 2 efficiency cores, 16-core GPU
(`MTLGPUFamilyApple7`, simdgroup matrix, **no tensor API**), 16 GB unified,
`recommendedMaxWorkingSetSize` 12.7 GB, macOS 27.

Model: `thinkingmachines/Inkling-2-Mini`, 24 physical layers / 48 visits
(middle 12 layers run 3×), 128-expert MoE with 8 active, 5.4B active params,
hybrid local/global attention (20 of 24 layers are SWA), 1M trained context.

Method: one engine at a time, with the other engine stopped. Prompts are the
llama.cpp README slices in `data/`; the real tumwater fixture is not on this
machine. `llama-bench` numbers are medians of one repetition (spread across
repeats is ~1-5%); wire numbers are from `scripts/openai_stream_bench.py` and
`scripts/turn_loop_bench.py`.

### Engine shoot-out

Both engines were given the same 26B/A5.4B model at a size that fits 16 GB.

| engine | weights | decode, 1 stream | aggregate | prefill | long prompt |
|---|---|---:|---:|---:|---|
| **llama.cpp** pinned 4af4bb6, IQ2_XXS | 7.89 GiB | **15.9 t/s** @0, 14.8 @4k, 13.1 @8k | **25.4 t/s** at 4×16k; **19.4 t/s** at 2×64k | 126 t/s pp512, 94 t/s pp8192 | 7.5k prompt: 121 s cold, 0.41 s cached |
| LAMQ (MLX) 8.9 GB + DSpark drafter | 8.85 GB | 16.1 t/s on a 34-token prompt (3.21 tok/check); **2.4 t/s at 4k** | n/a, one request at a time | **196 t/s at 4k** | **OOM at 8k** |
| LAMQ (MLX) 8.9 GB, serial | 8.85 GB | 12.3 t/s, 256-token prompt | n/a | — | OOM at 8k |

LAMQ's prefill is 2-3× llama.cpp's, but it cannot hold a session-sized prompt
in 16 GB: the 8k prompt fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory`
even with `--prefill-chunk 2048`. Its server also runs one request at a time
(HTTP 503 while busy) and only reuses prompt prefixes on loopback without a
bearer key. Rejected for this fleet.

The M5 branch's engines do not run this model: Splash is closed-source and has
no `inkling2_loop`; mlx-serve has no support and its MLX 4-bit Inkling build is
17.3 GB; Homebrew llama.cpp v1.0.0 (b12359) also predates `inkling2_loop`.

### 64k/slot shape (required)

The target is at least 64k context per slot with 1-3 slots. Every row below was
started at `-c NP*65536`, IQ2_XXS, q8/q4 KV as noted, `-cram 0`, `-ctxcp 1`.

| slots × ctx | KV | ub | ncmoe | starts? | warm aggregate | per stream | cold 4k TTFT (2 at once) |
|---|---|---|---:|---|---:|---:|---:|
| **2 × 64k** | **q8_0** | **64** | 0 | **yes (default)** | **19.41 t/s** | **9.6 t/s** | 165.4 s |
| 2 × 64k | q4_0 | 128 | 0 | yes | 18.66 t/s | 9.3 t/s | **136.1 s** |
| 2 × 64k | q8_0 | 128 | 4 | yes | 11.22 t/s | 5.5 t/s | 355.3 s |
| 2 × 64k | q8_0 | 128 | 0 | **no** (Metal OOM) | — | — | — |
| 2 × 64k, Q2_K_XL | q4_0 | 128 | 0 | yes | 18.38 t/s | 9.1 t/s | 146.0 s |
| 2 × 64k, Q2_K_XL | q8_0 | 64 | 0 | starts, OOMs on two concurrent 4k prefills | — | — | — |
| 2 × 64k | q8_0 | 64 | 4 | (ub64 q8 no-ncmoe fits; ncmoe not retested) | — | — | — |
| 1 × 64k | q8_0 | 128 | 0 | yes | not fleet-benched | — | — |

The warm-prefix TTFTs were 1.03 s (q8/ub64), 0.54 s (q4/ub128) and 1.04 s
(q8/ub128/ncmoe4) for an identical 4k prompt. The q8 arm is 4% faster in
aggregate than q4 and keeps full KV precision; q4 prefills 18% faster because
ub128 is allowed. q8 at ub128 fails to allocate the graph compute buffer, so
the 64k shape trades ubatch (prefill) for KV precision and decode.

A 62,970-token prompt was then sent to the q8/ub64 default end to end; the
result is in "Long-prompt check" below.

### Long-prompt check (64k end to end)

A 62,970-token prompt (246,304 characters from `data/prompt_128k.txt`) was sent
to the default 2 × 64k, q8_0, ub64 server with `max_tokens = 4`.

| run | TTFT | prefill average | result |
|---|---:|---:|---|
| cold, first request | **1570.56 s** | 40.1 t/s | completed, no OOM |
| identical prompt again | **2.02 s** | cached prefix | completed |

The server's prefill chunks fell from 77.9 t/s at 2k tokens to 42.2 t/s at
57k. The 64k slot is usable end to end, but a cold 63k prompt costs 26 minutes;
the cached follow-up is 2 s. That is the number that decides whether a long
session is practical on this machine.

### Quants

| quant | file | llama.cpp size | pp512 | tg64 | 4-way 16k×4 | Unsloth KLD | top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UD-IQ2_XXS** (default) | 8.49 GB | 7.89 GiB | 125.6 t/s | **15.87 t/s** | **25.4 t/s** (ub512) | 0.0726 | 90.6% |
| UD-Q2_K_XL (`QUALITY=1`) | 9.14 GB | 8.50 GiB | 123.7 t/s | 15.55 t/s | 24.2 t/s (ub256) | **0.0595** | **91.6%** |
| UD-IQ1_S | 7.76 GB | — | — | — | — | 0.0911 | 89.4% |

Q2_K_XL is 5% slower in aggregate and needs `-ub 256` (the 16k×4 shape OOMs
with ub512), but has better KLD/top-1. IQ2_XXS is the speed/default choice on a
16 GB machine; the quality table is Unsloth's, not measured here. IQ1_S was not
downloaded: the 0.25 GiB saving does not buy a shape that IQ2 cannot fit.

### Decode at depth (IQ2_XXS, 1 stream)

| depth | q8_0 KV | f16 KV |
|---|---:|---:|
| 0 | 15.56 t/s (15.87 in a second run) | 15.32 t/s |
| 4096 | 14.80 t/s | 13.82 t/s |
| 8192 | 13.08 t/s | 14.45 t/s |

q8 is kept for the four-session shape. f16 was not consistently faster and
costs ~0.5 GiB at 8k/slot.

### Prefill

| ubatch | pp512 | pp2048 | pp8192 |
|---|---:|---:|---:|
| 512 (default) | 118.3-125.6 t/s | 106.5 t/s | 94.0 t/s |
| 1024 | 125.6 t/s | 102.7 t/s | 84.8 t/s |

Wire TTFT at 8k×1: 63.1 s for a 4k prompt (server chat template), 121.0 s for
7.5k; the same prompts resume from cache in 1.25 s and 0.41 s. Prefill, not
decode, decides cold-turn latency on this machine.

### Per-stream push (2026-11-24)

The requirement is 15 t/s per stream at 64k. The 64k default reaches **14.1 t/s
wire / 15.3 t/s engine timing**. Two faster engines were measured and fail on
context or correctness.

**llama.cpp matvec tuning (M1, IQ2_XXS).** Swept `N_R0_IQ2_XXS` / `N_SG_IQ2_XXS`
in `ggml-metal-impl.h`, rebuilt, `llama-bench -n 64 -d 4096 -ub 128`:

| nr0 / nsg | tg t/s |
|---|---:|
| 4 / 2 (upstream) | 14.66 |
| 8 / 2 | 15.12 |
| **8 / 4 (kept)** | **15.14-15.34** |
| 16 / 2 | 15.03 |
| 16 / 1 | 14.93 |
| 8 / 1 | 14.92 |
| 4 / 4 | 14.67 |

Pipeline variants on the tuned kernel: `-t 6` 15.37, `-t 8` 15.34, `-t 4`
14.84, `--poll 100` 15.20, `-nopo 1` 15.35, `-lm mlock` 14.74 (worse).
Prefill is unchanged (~82 t/s pp512 @ d4096). Wire, 1×64k, q8, ub128:
**14.1 t/s** (rep 2, 126 tok / 8.86 s), cold 4k TTFT 66.6 s, cached 0.34 s.

**Strata 0.1.67, native SQ-10 pack, DSpark.** Officially supported for a 16 GB
Mac. At 2k context: **19.9 t/s per stream** (128 tok / 6.39 s), cold TTFT
14.5 s, cached 0.10 s. The engine sizes the KV from the working set and clamps
the requested 64k:

| launch | auto context | KV |
|---|---:|---:|
| `--context 64k --kv int8 --parallel 2` (default) | 3,776 | 556 MiB |
| `--context 64k --kv q4_0 --parallel 1` | **12,288** | 544 MiB |

SQ-10 weights are 9.75 GiB; 64k q4 KV is ~2.8 GiB, over the 11.84 GiB working
set. The GGUF path (UD-IQ2_XXS) allocates a **15.00 GiB arena** and OOMs even
at 4k. Strata is the fastest correct engine here, but cannot meet 64k.

**erisinky (forked Rust + Metal engine).** With the 8.9 GiB Metal buffer limit
worked around by splitting the zero-copy weight mapping at a tensor boundary,
it runs and reports:

| context | prefill | decode |
|---|---:|---:|
| 26 tokens | 517 t/s | 54.8 t/s |
| 5,628 | 403 t/s | 40.4 t/s |
| 32,324 | 1,030 t/s | 29.9 t/s |
| 62,985 | 1,556 t/s | 24.4 t/s |

But **every prompt decodes degenerate tokens** (`!!!`, or random tokens with
sampling). Reproduced with the split and with a single clamped buffer; with
`INK_NO_WARM` and with each buffer warmed; with batched prefill and with
token-by-token prefill through the decode kernels; greedy and sampled. The
engine logs `unexpected tensor accumulator layout on this GPU/OS: using the
slower prefill path`; its kernels are validated on M5, and M1 is where the
numbers diverge. Rejected: fast and 64k-capable, but not numerically correct
on this machine.

Conclusion: **14.1 t/s wire (15.3 engine timing) is the correct 64k ceiling
here.** 15 t/s needs an M1-correct erisinky kernel path or a Strata pack below
~9 GiB.

### erisinky M1 fork (2026-11-24)

`Eriskii/erisinky` is a from-scratch Rust+Metal Inkling engine whose M5 numbers
are 1.9× llama.cpp decode. Ported to this M1 Pro:

* **Metal's max single buffer is 8.85 GiB**, below the 16.3 GiB Q4_K_M file.
  The first split at a tensor boundary was not page-aligned and mapped the
  second buffer as zeros; a 16 KiB-aligned split plus a 64 KiB overlap reads
  correctly (`patches/erisinky-m1.patch`).
* **Non-resident file pages read as zeros** on this M1: any tensor beyond the
  resident set returns zero, so a 16.3 GiB model cannot work on 16 GB even when
  split. The model must fit in RAM and be warmed.
* Built an **8.3 GB Q2_K/Q2_0 model** (`scripts/quantize_inkling_m1.sh`):
  Q2_K gate-up, Q2_0 down, Q4_K/Q6_K dense. Added Q2_K (type 10) and Q2_0
  (type 42) decode/prefill kernels to the fork. The custom model is coherent
  in llama.cpp.
* **Prefill is correct on M1**: `inkling check` on the Q2_K model with
  `INK_PF=1` gives pos 0 argmax 220 (" Paris") at KL 0.0917 vs llama.cpp.
* **Decode is nondeterministic on M1.** With `INK_SEP_TOPK=1` the standalone
  top-k fixes pos 0 (argmax 220, KL 0.18-0.37 depending on run); the fused
  top-k in `k_mv` was one real bug. Past pos 0 the decode logits vary run to
  run and eventually go to zero/NaN. Ruled out: serial Metal dispatch, zeroed
  activations, zeroed atomic counters, fused/separate attention combine,
  a resident 8.2 GiB Metal weight buffer, fixed expert selection, and separate
  top-k. The remaining suspect is `k_attn`'s split/merge path; prefill
  attention (`k_attn_b`) is the oracle and is deterministic.
* **Hybrid that works**: prefill attention (correct) + decode MoE (verified) +
  matvec dense. `INK_PREFILL_DECODE=1 INK_MV_G1=1 INK_DECODE_MOE=1` produces
  correct text and **17.31 t/s at short context (n=16)**. It falls with depth:
  **11.88 t/s at 5.6k** and **3.44 t/s at 32k**, because the prefill attention
  t=1 path scales with keys. A templated **AQT=1** attention
  (`INK_ATTN1=1`) was slower still (8.45 t/s at 5.6k): the key loop, not the
  padded query rows, dominates.
* The decode path's remaining problem is a real nondeterministic race in
  `k_attn`/its merge: repeated `check` runs on the same input give different
  logits (argmax 220 vs 149917) and sometimes NaN/zero, even with serial Metal
  dispatch, zeroed activations, zeroed atomic counters, a resident 8.2 GiB
  Metal weight copy, fixed expert selection and separate top-k. Prefill
  attention is deterministic and exact.
* **Single-query KV-ring decode attention (`k_attn_q1`) is implemented**:
  split-K over the persistent ring, four warps per split, one key per four
  lanes, online softmax in registers, deterministic `[m,l,o]` partials and the
  existing split combine. It is correct against the prefill oracle (greedy
  prefix matches at 5.6k).
* **Correct 64k result: 12.26 t/s** (65 532 tokens, `INK_QATTN=1
  INK_PREFILL_DECODE=1 INK_MV_G1=0 INK_DECODE_MOE=1 INK_WARM_AFTER=1
  INK_SPLITS=128`, 3 loop passes). Warm-after matters: cold weights gave
  8-9 t/s, and the host was noisy (`mediaanalysisd` ~50 % CPU).
* **The ceiling is not attention**: skipping `k_attn_q1` and its combine reads
  **15.56 t/s** at the same depth; skipping attention plus combine still leaves
  **15.23**. The 64k KV read itself is ~2.35 GB/token, so a perfect f16
  attention still costs ≥11 ms at 200 GB/s. The remaining headroom is the
  3-pass loop stack, not the kernel.
* **A 2-loop-pass speed mode reaches 15.26 t/s** (`INK_PASSES=2`) but the
  greedy output diverges from the 3-pass model (it leaves the `!pip install`
  continuation), so it is not the same model. 3 passes remains the default.
* Tiling K through threadgroup memory to fix strided reads made q1 slower
  (10.8 t/s); the L1 already hides the stride. AQT=1 prefill attention, 8-bit
  K/V and 32/64/256 split counts were all measured and none beat the 4-lane
  q1 at 3 passes.

So the fork is at **12.26 t/s at 64k with the exact 3-pass model**, against
**3.44 t/s** before q1. **15 t/s at 64k is only reached by dropping a loop
pass**, which changes the model; the exact path is bounded by the 15.56 t/s
attention-free stack. This is a hardware/stack ceiling on 16 GB, not a
remaining attention bug.
### Speculative decoding attempt (2026-11-24)

`INK_SPEC=1` adds speculative verification to the hybrid path:

* n-gram drafts of up to 4 tokens from the prompt/generated history;
* logits and argmax for every verification row (`slogits`/`samax`);
* per-token conv-state history and `k_cs_restore` for exact rollback when a
  draft is rejected part-way;
* exact no-draft verification matches the baseline at 64k (11.7 vs 12.0 t/s).

Measured draft acceptance on the 64k README prompt was 11/28 (up to 4
consecutive tokens), but speculative decoding is **slower**, not faster:

| path | 5.6k | 64k |
|---|---:|---:|
| no spec | 15.28 t/s | 12.26 t/s |
| spec, no draft | 15.3 | 11.7 |
| spec, n-gram drafts | 13.08 | **1.42** |

The 64k verification batch cannot use `k_attn_q1` (it is single-query). It
falls back to prefill attention: the scalar `k_attn_b8` path over 64k is
several times slower than q1, so a 5-row verify costs more than the tokens it
accepts. The MPP `k_attn_bt` path is faster but produces different logits from
q1 on M1, so it is not usable for exact verification. A multi-query version of
the q1 kernel is the missing piece; it has to share the KV read without
multiplying the scalar softmax work.

So speculative decoding does not reach 15 t/s on this M1 either. The exact
3-pass result remains **12.26 t/s at 64k**.
### Latest ErisInky (`4be5bed`, 2026-11-28)

Upstream gained 13 commits: 256K tiered KV, batched/paged decode, Multi-Stream,
persona/offload modules, and a **B=1 streaming matvec path** in `kv256k`
(+54-76 % single-stream decode on M5). Ported to M1 at
`~/opt/erisinky-latest` (patch `patches/erisinky-latest-m1.patch`):

* single 8.2 GiB Metal buffer (`wptr` no longer splits weights);
* Q2_K/Q2_0 gate-up/down and Q4_K/Q6_K dense support;
* q1 + the prefill-per-token hybrid, because latest `layer_b` lost the
  `INK_DECODE_MOE` path and the dense `run` path still uses the broken M1
  decode kernels.

Measured with the same 8.2 GiB model:

| path | 5.6k | notes |
|---|---:|---|
| latest `run` (staged decode) | — | 5.65 t/s at 2k, wrong/slow M1 decode |
| latest + hybrid + q1 | 10.08 t/s | 16 tokens, 5.6k |
| previous fork + hybrid + q1 | **12.26 t/s at 64k** | still faster |

The upstream wins are in `batch`/`kv256k` and require the M5 fp16 tensor path;
the standard dense single-stream path is slower on M1 than the pre-4be5bed
fork. Latest is kept side-by-side rather than replacing the faster M1 build.
### Latest B=1 streaming path on M1

`inkling kv-run` was added on the latest tree to drive the actual
`Kv256kPool` B=1 streaming path: the prompt is prefilled by the dense engine,
then `load_session_from_engine` compresses its KV into WHT-KV4 pages and
decode runs through `encode_decode_step_b1_mv` (streaming `k_mv` projections,
`k_wo_mv_hcs`, `k_moe_gu`, `k_moe_down_hcs`, Tiered-SWA, sparse WHT attention).

Measured at 5.6k with the same model:

| path | decode |
|---|---:|
| old fork hybrid + q1 | **14.6 t/s** |
| latest `kv-run` B=1 streaming | 1.50 t/s |
| latest B=1, skip gate-up | 9.32 t/s |
| latest B=1, skip attention | 1.55 t/s |

The B=1 streaming path **does not produce correct tokens on M1**. After
bypassing the M5 `hgemm` assert, `kv-run` prints
`<|message_model|>!!!!!!!!` instead of the dense continuation (`The user has
pasted...`). The 1.5 t/s is therefore not a valid throughput result, and the
apparent gate-up cost is partly garbage/random expert traffic.

The B=1 path is not merely optimized for M5: its QKV epilogues write half
q/gate, `k_wo_mv_hcs` consumes half `agh`, `k_attn_sparse_wht_b` consumes half
q/r, and `k_moe_down_hcs` reads FP16 CS. Those half/M5 accumulator layouts are
the exact paths that are wrong on M1. Porting it requires replacing the B=1
half-activation/CS chain with the fp32 path, not just deleting the assert.

### Attempted fp32 B=1 port

Ported the B=1 activation and WO chain to fp32: QKV `q`/`gate`, kvprep q,
tiered-SWA q/gate, sparse-WHT gate, both attention outputs, and
`k_wo_mv_hcs` input/output via `dot_q4k`. Output is still
`<|message_model|>!!!!!!!!` at 1.46 t/s. Skipping WO+GU yields mixed-language
garbage (21 t/s); skipping attention/WO/GU separately does not restore text.

The corruption is therefore in the compressed-KV/CS/HCS state, not a single
activation read. Still M5-specific: FP16 `cs_pool_hcs` for SWA/WO/MoE-down
state, half `qp`/`rp` and WHT-KV page layouts in `k_attn_sparse_wht_b`, and the
CS ring/rotation in `k_broadcast_cs_hcs` / `k_state_upd_hcs`. Those must be
rewritten together; the partial fp32 conversion is not valid throughput.

The old dense hybrid remains the only correct M1 result: **12.26 t/s at 64k**.






### Fleet shape: 4 × 16k (IQ2_XXS, q8 KV, ub512, `FLEET=1`)

This is the highest aggregate shape measured, not the default. It is here
because it sets the upper bound on decode throughput when 64k/slot is not
required.

| metric | value |
|---|---:|
| decode aggregate, warm prefix | 25.4 t/s |
| decode per stream | 6.3 t/s |
| TTFT, warm prefix | 1.25-1.30 s |
| cold 4k prompt, 4 at once | TTFT 153-243 s |
| turn loop, 4 sessions, 2-4k contexts, 128 out | 3.0 turns/min |
| turn-loop aggregate output (incl. prefill) | 6.28 t/s |
| turn-loop aggregate prefill | 205 t/s |
| turn-loop TTFT p50 / p90 | 32.8 s / 125.7 s |

llama.cpp's startup allocation at this shape: 7.61 GiB Metal model buffer +
469 MiB mapped, KV 136 MiB per 8k on 8 full-attention layers plus 127.5 MiB
for the 40 SWA layers, 3.66 MiB recurrent state, ~991 MiB compute buffer.

### Context that fits

| slots × context | ubatch | starts? |
|---|---|---|
| 4 × 16k | 512 | yes (`FLEET=1`; not the 64k default) |
| 4 × 16k, Q2_K_XL | 512 | **no** (Metal OOM) |
| 4 × 16k, Q2_K_XL | 256 | yes |
| 4 × 32k | 512 or 256 | **no** |
| 2 × 32k | 512 | **no** |
| 2 × 32k | 256 | yes |
| 1 × 32k | 256 | yes |
| 1 × 32k | 512 | **no** |
| 2 × 64k | 64 | yes (default; q8 KV) |
| 2 × 64k | 128 | **no** with q8 KV; yes with q4 KV |
| 1 × 64k | 128 | yes with q8 KV |

The failure is the graph compute buffer at 32k×ub512, not the KV cache: the
same 32k slot starts with `-ub 256`. Four 32k slots still OOM with 256.

### Rejected levers

* **DSpark speculation.** The unsloth `dspark-Inkling-2-Mini-Q8_0.gguf` has a
  `joint_proj.weight` of 5120×768 where llama.cpp's loader expects 2816×768,
  and after relaxing that it is a head-only delta (38 tensors vs 58 expected:
  no layer q/k/v, no `fc`). `_Old` instead has `markov_w1` 201024 columns while
  the tokenizer has 200058. Neither loads. No Metal speculative decoder exists
  for the looped architecture.
* **n-gram speculation.** Copy-heavy 4k prompt: 14.3 t/s (`ngram-simple`),
  14.8 (`ngram-map-k`) vs 14.9 baseline. General prompt: 13.6/14.8 vs 14.8.
  No win, so it is off.
* **CPU MoE split (`-ncmoe`).** Decode 1 stream: 4 layers 15.80 (free),
  8 layers 11.14, 12 layers 7.70, 16 layers 5.88. Prefill collapses after 8.
  At 4 slots, 4 CPU layers costs 22% aggregate (19.9 vs 25.4). It does not
  unlock a larger context that IQ2/all-GPU cannot already run.
* **f16 KV / FA off.** 15.7 vs 15.6 t/s at depth 0; f16 costs memory and q8
  needs FA. Kept `-fa on -ctk q8_0 -ctv q8_0`.
* **Kernel rewrite.** The M1 has no tensor API, and the iq2_xxs `mul_mv_id`
  path already launches 8 experts × 288 threadgroups (nsg=2, nr0=4). Decode
  is latency/launch-bound (48 visits × ~15-20 dispatches), not bandwidth-bound
  (~12 GB/s effective of ~200 GB/s). The upstream pre-M5 kernels were left in
  place; the only fork is the build (runtime shader compilation, no Xcode).

### Client compatibility

`scripts/toolcall_smoke.py` against the default server: all three cases pass
(streamed `delta.tool_calls`, parallel reads, `finish_reason: tool_calls`);
reasoning arrives as `reasoning_content`, never inline `think`. llama.cpp
accepts any requested model id, so old `Qwen3.8-27B*` ids still return 200.

---

# RESULTS — Apple M5 Max, 128 GB (history)

Measured evidence for the previous branch. Every number here was produced
on that machine with the harnesses in `scripts/`, one server at a time.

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

### Reused M5/rebase pieces (2026-11-29)

Applied from `znation/erisinky@m5max-rebased` (`5852532`) to the latest M1
clone (`m1-latest`, `~/opt/erisinky-latest`):

* GPU-class split-K default: 8 on M1 Pro, stats via `INK_SPLITS` override;
* `INK_IGNORE_EOS` for exact-length decode benchmarks.

Added `scripts/build_erisinky_latest_m1.sh` for the latest (4be5bed + M1) tree.
The qwenrunner `mbp_m5max_128gb` branch’s ErisInky `serve.sh`, lanes, and
conversation state cache were reviewed but not ported: they live in the old
server/lane architecture, while latest upstream has no `serve` command and the
B1 compressed-KV path is still not correct on M1.

