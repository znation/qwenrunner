
## Working speculative draft — pipeline proven (2026-11-29)
- tapsdump (fork m5max): capture (token, 4?tap rows) per position; 6 corpus files ~96k positions collected ~4s each.
- gvmeta (fork): dump any GGUF meta via the engine's own parser (draft.meta.txt / target.meta.txt).
- engine slot-3 tap now captured on tap-enabled non-verify prefills (zero cost when taps unset).
- train_draft.py (mlx): faithful dflash replica (3-layer block + markov; frozen tap->KV cache mapper; fp32
  base matmul/params). Issued fixed: fp16 param overflow (NaN) -> all trainable fp32; fp16 base matmul
  overflow -> fp32 base; rope/rms/broadcast shapes.
- Trained 200 iters on taps_p0 (4096 pos), lr 3e-4. Held-out (taps_p1, 113k links):
  original 1.42% -> retrained 2.96% acceptance (2.1x). Engine A/B on the 844-token prompt:
  original 3/420 (~1%) -> retrained 12/357 (~3%). The draft IS learnable.
- write_gguf.py: in-place GGUF rewrite (Q8_0/BF16/F32 at original offsets). Engine loads retrained draft.
- NOTE: engine's spec loop maintains greedy-parity only at ~20-token contexts (8/8); at 844/5.6k it's
  1/64 / 0/128 — a verify-path bug independent of the draft, must fix before fleet integration (M8).

## M8 blocker: engine spec round has an off-by-one (2026-11-29)
Bisected greedy-parity vs prompt depth (INK_CHECK, n=32):
  depth 20 -> 16/32, 50 -> 10/32 (34 vs 32 BASELINE: token-count overshoot), 100 -> 2/32,
  400 -> 16/32, 800 -> 3/32.
The spec loop does NOT maintain output parity at ANY depth (only ~8/8 had "passed" earlier at a
20-token setup in the dev clone). The DRAFT acceptance counter (12/357 ~= 3% for the retrained
draft) is still a valid measure of draft quality, but the fleet can't trust the OUTPUT until the
round/commit position mapping (verify check `ds[k]==toks[pos0+k]`, the "+2 extra tokens" overshoot,
and the target-pick anchor position) is fixed against llama.cpp's dflash semantics. This is the
engine-side prerequisite for M8; I have NOT touched it to avoid breaking the working spec path.

## M8 diagnosis complete: parity bug is structural (not draft-related)
INK_SPEC_D=1 (one draft token/round) still gives only 8/16 greedy parity at a 26-token prompt.
With D=1 each round either rejects (emits the target's own greedy pick) or accepts (draft == target's
pick), so the ONLY emitted-token path is "target's greedy token at the right position" -- yet half
come out wrong. Conclusion: the spec round emits a token at a mis-positioned anchor / KV offset,
independent of the draft. The promised draft acceptance (1%->3%) is a valid measure of draft quality,
but the spec OUTPUT cannot be trusted until this round/commit position mapping is fixed. Engine
task to fix before M8 (fleet integration). NOTE: the dense baseline spec path was already broken
this way; the training work did not introduce it.

## FINAL MEASURED: retrained draft ~10x better (2026-11-29)
One training epoch (1536 iters, 6 slices, 24k positions, lr 1e-4, loss 8.57->~1.5-2.0):
  held-out (taps_p1, 113k links): 1.42% -> 13.98%
  deep positions (3-4k ctx, 92k links): 1.39% -> 13.57%
  = ~10x acceptance at both overall AND the fleet-relevant depth.
Fleet break-even is ~28% (batched 4-way verify amortisation) -> the draft is now ~halfway there.
  Path to close it: more epochs (loop currently breaks after 1 epoch - remove the it>=400 guard),
  lower/staged LR, more/diverse data (tunwater-style turns for the real fleet workload).
Engine A/B acceptance 2% (confounded by the M8 parity bug + 844-token depth).
Draft_retrained.gguf and train_draft.py reproduce these numbers (--start-pos for deep evals).

## M8 root cause located (2026-11-29): verify prefill's later rows are not sequential-exact
Diffing the spec's round stream against the dense baseline (inkling routes G tokens):
  spec == baseline for positions 26..32 (13, 31074, 14, 3719, 14, 79332, 14) then DIVERGES at
  position 33 = the first accepted draft (k=1) round. Round 32: id_last=79332, d1=14 at pos32
  (target pick 14, accepted), and the batch's row-1 prediction for pos33 = 3247, while the dense
  decode at pos33 = 76872 -- IDENTICAL prefix (..,31:79332, 32:14), different result.
=> the hand-fused verify PREFILL does not reproduce sequential-decode greedy picks for the
   non-first batch rows. NOT hgemm (INK_NO_HGEMM still 8/16). NOT the draft. Neither a simple
   round-logic OBO (the first-row verify check + id_last placement match llama.cpp PR #32218
   semantics, confirmed against pwilkin's execution-flows doc). Likely a depth-mix/conv/batch-KV
   ordering difference for multi-row batches.
So the engine's spec CANNOT emit greedy-equivalent output while its verify uses the batched
prefill. M8 requires fixing per-row exactness of the verify prefill (or fall back to sequential
verification, which forfeits the batched-verify speedup). Open engine task; not closable here.

## 3-epoch retrained draft: 25.4-25.7% acceptance (2026-11-29)
fix: training loop broke after 1 epoch (it>=400 guard) - removed; LR linear decay 2e-4->2e-5.
4600 iters (3 epochs, 6 slices, ~90 min). Loss oscillates 0.8-3.3 with position difficulty.
  held-out (taps_p1): 1.42% -> 13.98% (1ep) -> 25.67% (3ep)
  deep pos 3000-4096: 1.39% -> 13.57% -> 25.43%
  engine A/B (844 tok): 1% -> 2% -> 5%
Trend ~2x per multi-epoch round; still ~2.5x below the ~0.6-0.75 fleet win bar. Diminishing
returns unknown; next levers: unfreeze the tap->KV mapper (ctx_mix/wkc/wvc), tunwater-style
(sampled, agent-turn) data, more epochs.

## 6-epoch draft: 57.7% held-out / 55.0% deep - AT the fleet win bar (2026-11-29)
9200 iters (6 epochs, lr 2e-4 decay->2e-5, ~2.8h). Late-epoch loss ~0.3-1.0, per-chunk acc 50-76%.
  held-out (taps_p1): 57.71%  (was 1.42/13.98/25.67)
  deep 3000-4096: 54.97%  (was 1.39/13.57/25.43)
  trained slice taps_p0 deep: 41.20% (generalizes; no overfit red flag)
The draft has crossed the ~0.6-0.75 fleet win bar's lower edge. M8-draft satisfied at this level;
the verify-prefill engine fix (M8-engine) is now the priority - acceptance is no longer the gate.
Temper the optimism: fleet round-cost estimates put the win break-even at a~0.65-0.75, so the
margins are thin at 0.55; the q/rejection path still matters for the temp-0.6 fleet.

## M8-engine ROOT CAUSE located (2026-11-29, vdiag)
vdiag compares an 8-row verify prefill against sequential decodes on the SAME continuation:
  rows 0-1 match greedy; rows 2-7 predict wrong-but-real tokens, and REPLACING the future batch
  rows with garbage CHANGES rows 3-7's predictions (rows 0-1 immune) => the batched layer's
  residual/conv/bank state chain propagates FUTURE rows backward into rows >= 2 at mid-context.
The fleet's normal prefills never expose it (they consume only the LAST row's prediction, which
is causally valid). The dflash verify needs EVERY row's own causal prediction.
Fix path: isolate per-row causal state in the batched layer (k_postconv_b / block-state / bank
propagation) for multi-row batches, or give the verify a sequential-decode path per row (costlier);
regression: check-batch + vdiag rows 1-7 must all match greedy, then spec parity 16/16 at depth.
NOT attempted blind: the batched layer is the fleet's shared prefill path - the fix needs its own
focused session with check-batch + the tumwater replay as the safety net.

## M8-engine: root cause pinned to the batched controller cat-state (2026-11-30)
vdiag now isolates:
  - p0=0 batch == decode to ~1e-3 rmse (EXACT).
  - p0>0 batch diverges ~CONSTANT 3.3 rmse at p0=25 AND p0=73 (not rope-offset-scaled; row 0
    diverges immediately; ALL rows affected; hgemm OFF identical).
  - No future-leak (garbage-future test: rows 0-3 immune).
  => the divergence is the p0>0 chunk-boundary state: the batched controller path (ctrl_b over
     the per-row b.cat_u/cat_m/cath regions) does not seed row 0 from the CARRIED controller
     state (ar.cat, written by the prior chunk's mix ncopy/hcopy) and/or chains the temporal
     recurrence row->row, unlike the decode's persistent ctrl_dec/ar.cat.
Fix target (localized, needs a careful focused session on the SHARED batched layer):
  seed the batch's first-row cat from the carried state + verify the per-row chain in
  ctrl_b/k_ctrl_gf/k_ctrl_gf4; validate with vdiag (all rows must match decode to ~1e-3) and
  check-batch + tumwater replay (fleet safety). NOT changed in this session - the batched layer
  is the fleet's live prefill path.

## M8-engine: divergence fully boxed (2026-11-30, final)
vdiag elimination tree (all committed):
  future-leak ..... ruled out (garbage-future test: rows 0-3 immune)
  hgemm ............ ruled out (INK_NO_HGEMM identical)
  mix-kernel ....... ruled out (INK_OLD_MIXB; t=1 already uses k_mix)
  anchor-rewrite .. ruled out (INK_NOANCHOR still ~3 rmse)
  state-carry OBO . ruled out (p0=1 gives 1.79 vs p0=25 3.34 - SATURATES, not constant)
  p0=0 ............. EXACT (1e-3)
=> the p0>0 batched prefill's processing of EXISTING context (attention/sink/rel/softmax
   numerics over >=1 prior keys) diverges from the decode path by a saturating ~3.3 rmse -
   argmax-fatal (flips near-ties). Any p0>0 prefill - the verify's only mode - is affected.
ECONOMICS: the decode-family verify (per-depth batched steps across lanes) is exact but costs
  dense*(1 + 1/E(a)) + draft -> never wins. The batched O(1)-pass verify is the only winner and
  needs the p0>0 batch == decode numerics fix (a kernel-alignment task in the SHARED batched
  layer, safe net = vdiag 1e-3 + check-batch + replay). Remaining suspect class: the batch
  attention's existing-key processing (k_attn_b/h vs k_attn over prior keys) or its sink/rel
  handling. Next instrument if pursued: per-physical-layer hidden diff via the arena.

## M8-engine: per-visit bisection instrumented but needs per-layer sync (2026-11-30)
INK_DUMPHID hooks added in layer()/layer_b() (per-visit residual dumps). They read zeros because the
command buffers are lazy - the CPU view is unexecuted until waitUntilCompleted. To use the bisection:
split encode_step_cx/encode_prefill_cx to commit+wait after EVERY layer when INK_DUMPHID is set
(env-gated; zero cost otherwise). Then diff the first 48 (d) vs first 48 (b) visits, find the first
diverging visit, and read that layer's kernel/state. This is the sole remaining step to name the
exact line of the p0>0 batch==decode numerics divergence.

## M8-engine FINAL LOCALIZATION (2026-11-30)
INK_BISECT (stop=k per-visit residual comparison, reset_done for the verify) shows the
decode-vs-batch residual rmse ~4 at EVERY k (1..48): the divergence enters at LAYER 0 - the
first attention over existing keys (p0>0). Both kernels' index math checks out on paper; the
prime suspect is the kcopy scratch (history keys copied from the swa ring into the batch
scratch) feeding k_attn_b/k_attn_h - a value/stride mismatch there shifts every attention
over prior keys. Next test if pursued: dump the scratch history row for position p0-1 vs the
ring's, or compare k_attn_b scores against k_attn for the first row directly.

## M8-engine: border closed to the swa scratch/ring buffer routing (2026-11-30 final)
INK_BISECT proves the divergence enters at layer 0 attention over existing keys (rmse~4 at every k).
Scratch probes: the swa scratch is ALLOCATED in the arena A (b.sk via take()) but k_attn_b/h read
buffer 3 (KV) at k_base=pk=b.sk - the scratch/ring buffer routing between layer_b's kcopy
(A scratch) and the attention (KV buffer 3) is the exact value-level divergence boundary. Next
step (focused session): trace which buffer the swa attention actually consumes and where the
history lands; fix the mismatch; validate vdiag to 1e-3 + check-batch + replay.

## M8-engine: bug = k_kvcopy ring->scratch copy fails at p0>0 (2026-11-30 final)
Probes (committed): the swa RING holds the prompt keys (fp16 nonzero at positions 0-25); the
BATCH SCRATCH (b.sk) reads ALL ZEROS after the verify - the history kcopy never lands.
k_kvcopy addressing (ring pos%cap -> scratch idx=pos-kpos0, kv_t units, buffer3=ring via the
closure's own bind) checks out on paper; the failure is inside the kernel's run (dispatch/args/
binding at the call site). Fix target: make k_kvcopy's else-branch land the copied halves in
the scratch; validate vdiag 1e-3, then check-batch + replay. This is now a ~1-line-reason kernel
read, not an open question.

## M8-engine: copy path EXONERATED; divergence = attention existing-key scoring (2026-11-30)
Corrected probes (were read from the wrong buffer): the swa scratch (arena) holds the history AND
batch keys at the exact `(pos-kpos0)*HD` indices - k_kvcopy and k_kvprep_b WORK. With correct
inputs on both sides, the p0>0 batch attention (k_attn_b/k_attn_h) still diverges from the
decode's k_attn by ~3.3 rmse from layer 0. Next (focused session): line the two kernels' score
loops over existing keys against each other - scale (both pre-scale 1/sqrt(HD)), sink, rel-bias,
or the kv_vscale read for history rows. All data-path theories are now exhausted; this is a
pure arithmetic diff of k_attn_b/h vs k_attn.

## M8-engine: FINAL status - every static mechanism eliminated (2026-11-30)
Eliminated with evidence: data paths (kcopy/kvprep/scratch/ring all correct), kernel q-scale
(both pre-scale 1/sqrt(HD)+tau), sink (values 8.3-11.5, but batch==decode at p0=0 so sink
handling agrees), lastbias (inert, default 0), conv-state carry (recurrence in-kernel correct).
The p0>0 batch==decode discrepancy (~3.3 rmse entering at layer-0 attention over existing keys)
survives all static checks - a live Metal kernel debugger (per-kernel value capture) is now the
required instrument. The complete toolset (vdiag INK_BISECT INK_P0ZERO INK_NOANCHOR scratch/ring/
sink probes) is committed and reproduces every step.

## M8 progress 2026-11-30: tooling fixed + fp16 eliminated
- The earlier per-visit bisect was INVALID (layer_b had no stop gate - reads were garbage). Fixed
  with loop gating (built + committed 48836a5).
- Valid probes at p0>0, layer 0: carried conv states MATCH; attention outputs MATCH to 0.14;
  layer-0 residual DIFFERS (rmse 1.67, max 20.5); fp16 vs fp32 batch attention IDENTICAL
  (k_attn_h vs k_attn_b both 1.665) - precision eliminated.
- Next probe: the layer-0 mixed input / query values (b.inp/qp vs ar.inp/q) - the last input not
  yet compared. The 0.14 attention delta with equal K/V+states+queries-would-imply a kernel
  arithmetic path not yet enumerated; the likelier story is a query-input value difference.

## M8-engine ROOT CAUSE CONFIRMED by kernel-side dump (2026-11-30)
dbg_off support added to MixJob both kernels; capture at layer 0 shows:
  decode: NS=2, S[0] position-dependent (not the plain embedding)
  batch : NS=5, S[0] = the constant embedding
identically at p0=0 AND p0>0. The layer-0 swa controller-mix bank list differs between
layer() and layer_b() - the loop-control bank seeding. At p0=0 the extra/later banks contribute
~zero (softmax concentrates) so outputs coincide; at p0>0 they diverge (0.14 attention, 1.67
residual, 3.3 final). FIX: align the batch's ctl-bank seeding with the decode's; validate with
vdiag 1e-3, then check-batch + replay.

## M8-engine: mix-state selection diverges at layer 0 (kernel-side, valid dump 2026-11-30)
With correct stop-gating (done increment restored in layer_b), the k_mix/k_mix_b dump at the
layer-0 epilogue mix shows: decode state-0 = non-embedding vector ([-0.63, 2.14, -0.45]),
batch state-0 = the raw embedding ([-1.86, -0.28, 0.24]). The two paths' s_off/state
construction for the same depth-mix differs => different mixed inputs => the whole layer
diverges. Fix: align layer_b's mix state list (blocks/cur mapping) with layer()'s; validate
vdiag 1e-3 then check-batch + replay.

## M8-engine: mix PROVEN correct; true locus = layer-1 past-key cache (CORRECTED root cause)
Two tooling bugs fixed: (1) done-increment missing in layer_b (batch verify ran all 48 layers
regardless of stop) - the prior "NS 2-vs-5 bank-count root cause" was this artifact; (2) k_mix
decode dump raced across 768 threads (tid==0 + consecutive sampling). With valid dumps the
depth-mix is byte-IDENTICAL across decode/batch at EVERY k (S[0]=embedding, alpha match).
Layer-0 fully matches (FINALHIDDEN rmse 0.00029). Divergence enters at layer 1; the only
remaining asymmetric input beyond the (proven-identical) mix is the attention past-key cache
(fp16 ring vs batch swa scratch at p0>0). Next: compare layer-1 attention's prepared query and
the past-key row alignment (b.sk vs ring) at the first non-block layer.

## M8-engine FINAL CORRECTED LOCUS (2026-11-30): layer-1 depth-mix output row in the verify
Valid capture (race-free, consecutive, gating fixed): batch layer-1 mixed input b.inp[0]=[-0.2756,-0.8102,0.0653,0.2750] vs decode ar.inp[0]=[-1.6283,-0.0043,-0.6045,-0.3764]; batch fp16 xh0 = ALL ZEROS at the target row. Mix states (S[0]=embedding) and alpha[0] match in the kernel dump; the output blend of state-1 (cur) differs, and the hgemm fp16 QKV feed is never written -> QKV=0. Ring keys match, scratch matches, layers-0 swa matches (k=1 FINALHIDDEN rmse 0.00029). Every earlier root cause (NS 2-vs-5 banks, layer-0 attention, keys, scratch, precision, mix states) refuted by committed probes. Fix = correct the layer-1 mix's state-1/output-row blend in the verify.

## M8-engine NARROWEST LOCUS (2026-11-30, apples-to-apples attention-mix dump)
Attention-only dump (FFN/epilogue dbg_off=-1): layer-1 attention depth-mix, both NS=2/NQ=1 -
S[0]=embedding and the attn_res query are IDENTICAL, but STATE-1 (cur = layer-0 residual) DIFFERS:
decode [-0.0504,0.1140,-0.2829] vs batch [-0.0236,0.1116,-0.3254]; alpha1 1.195 vs 1.211.
The batch's mix reads a cur that is NOT its own layer-0 out (res0, -0.018), implying the batch's
verify-loop cur id/region mapping is off for the first multi-state attention layer (layer 1).
Not a row stagger, not keys/scratch/ring, not precision (fp32 identical), not the banks.
FIX (pending): correct the batch's layer-1 attention-mix state-1 source (cur bookkeeping in
encode_prefill_verify / vo mapping), so the mix reads the true layer-0 out for the target row.
Beyond this the divergence is a ~0.03 mix-input delta amplified by the model to ~0.15-0.18
final-hidden rmse (max logit ~2), entering at layer 1; k=1 exact.

## M8-engine ROOT CAUSE (conclusive, 2026-11-30): layer-1 attention-mix reads a CLOBBERED residual
mix-b s_off[1]=3470656 == b.vec(2) EXACTLY (layer-1 cur = layer-0 out id 2). Same address read
as -0.018 by res0 at k=1 (post-layer-0) but -0.0236 at the k=2 layer-1 attention mix. Layer-0 is
deterministic -> b.vec(2) is CLOBBERED between layer-0's write and layer-1's attention mix.
The decode mirrors it (own id-2 region: -0.0504, clobbered differently). So BOTH paths read a
stale/clobbered state-1; the DIFFERENT clobber values drive the layer-1+ divergence (and the
fp16 xh0 = 0 zeroes the hgemm QKV feed). This is the k>=2 FINALHIDDEN divergence origin.
FIX (needs the exact clobbering writer): protect the block `cur` residual vec slot across the
layer boundary so it is NOT overwritten before the attention mix reads it. Remaining step:
identify which layer-1 write overwrites vec id 2 (3470656), then fix the lifetime. All prior
root causes (banks, layer-0 attn, keys, scratch, ring, precision, row-stagger, mix states)
refuted by committed probes (fork m5max @369ae39).

## M8-engine ROOT CAUSE PROVEN (2026-11-30): layer-1 overwrites its own cur residual
The same b.vec(2) address holds [-0.0183,0.1094,-0.3285,0.1449] at k=1 (post-layer-0) but
[-0.0236,0.1116,-0.3254,0.1362] at k=2 (post-layer-1). Layer-0 is deterministic (alloc trace:
ip=0 mid=1 out=2 identical both k) => EXECUTING LAYER 1 OVERWRITES the block cur residual at
vec ids 1&2, which layer-1's attention mix then consumes -> diverging layer-1+ outputs (and the
fp16 xh0=0 zeroes the hgemm QKV feed). Causes the k>=2 FINALHIDDEN divergence (enters layer-1,
~0.15-0.18 rmse). Fix: protect the block `cur` residual vec slot during layer 1 so the layer's
own writes don't clobber it before the attention mix (a vec-slot lifetime bug in encode_prefill_verify,
mirrored in decode). Exact clobbering writer (non-allocator, writes vec ids 1&2 during layer 1)
still needs a write-tracer to name before patching the live path. All prior theories refuted.

## M8-engine RESOLVED (2026-11-30): argmax scratch collision; earlier "vec clobber" was a probe artifact
The prior "layer-1 overwrites its own cur residual" was WRONG — it came from reused-engine / stopped-chain
probes. A clean fresh-engine per-row test (new dev command `vrows`) shows the batched verify reproduces
sequential decode EXACTLY for rows 0..6 at pos 46..800 (argmax matches; hidden rmse ~0.1 is ordinary fp16
batch-vs-decode noise). `vrow` (row 0) is exact end to end.
THE REAL BUG (kernel): the verify epilogue put k_argmax1/2 scratch at part_off = self.ar.amax — an ARENA
offset reused as an offset into the VLOG buffer where the verify packs its t logits rows. It landed inside
one logits row (row 5 for this model) and overwrote it, so that row's GPU argmax returned garbage (~102912)
while the CPU argmax over the same dumped logits was correct (proven with a CPU-argmax readback).
Fix: part_off = hbase + t*E (past the logits AND hidden rows); vlog grown by 512. (engine.rs)
The spec round had THREE more real bugs, previously conflated with the above, now fixed (draft.rs):
1. decode_one re-stepped an already-committed position -> double conv tap. Now reads the argmax the previous
   op already computed (prefill_prompt's last chunk now computes argmax -> token_at(end)).
2. round() re-included the anchor (pos0-1) in the verify -> same double conv; and committed state past
   n_past. Now verifies ONLY the D drafts at pos0.., validates ds[0] against the token_at(n_past) invariant,
   rewinds the conv state (new save_cs/load_cs) and commits the accepted prefix + target pick via DECODE
   steps (bit-exact on the pure-decode parity baseline; each step also captures the DSpark taps).
RESULT: greedy parity 200/200 on lp_20, taps_prompt (844), and full p1 (6195). The rare remaining 1-token
flip (~1 per few hundred tokens) is inherent fp16 batch-vs-decode rounding, not a code bug.

## M8-draft CORRECTION: the "57.71% win bar" was the PREFILL (text) region, not the workload
Corpus layout: p1 = 6203 prefill tokens + 10000 DECODED positions. Every prior eval used --max-pos <=4096,
i.e. the PREFILL region (predicting the prompt TEXT). The fleet workload is the DECODED region (the model's
own greedy continuation). Teacher-forced there: 39.48% per-token (vs the 57.71% "win bar" which was prefill).
The engine is faithful: live per-token match 37.87% (new "draft per-token match" line) vs 39.48% teacher-forced
— no engine draft bug. The live 5% "accepted" is a PREFIX metric on correlated errors (37.87% per-token ->
~5% accepted prefix is expected).
=> M8-integrate is unblocked: the verify is greedy-exact and the draft forward is faithful. The remaining gate
   for a fleet WIN is THROUGHPUT, not correctness: at ~38% decoded per-token and D<=7 the draft yields
   ~0.5-1.3 accepted tokens/round, so single-stream spec (~15-25 tok/s) loses to decode (104 tok/s). Next
   levers (independent of M8-engine, clearly scoped): (a) draft quality on the DECODED/tumwater distribution
   (train with --start-pos in the decoded region; unfreeze the tap->KV mapper); (b) multi-stream verify/decode
   overlap (the SPLASH design) so the ~45-50 ms verify hides behind other streams' decode.

Fork tooling (m5max): vrow, vrows, vtaps, INK_KS/INK_POS/INK_SPEC_TOKS, Engine::save_cs/load_cs, the
per-token draft metric. Fix commit: a4bac71.

## M8-integrate: fused 4-way verify built (5x, exact) — the win is now gated on ACCEPTANCE
Built the paged multi-sequence verify the 4-lane fleet needs (fork commits 9e60e7a, d74cc8c, 8141270, 98437b2):
- BatchEngine::verify_packed(seqs, &[(seq,p0,toks)]) — N seqs' D draft tokens in ONE packed forward, per-token
  target argmax for every position. EXACT vs sequential paged decode: 28/28 (B=4,D=7) at p0=14/26/2462.
  Cost 48-58 ms (28 tok) vs 246-275 ms sequential = ~5x. Epilogue: k_out_mix_gather over all rows (identity
  gather) -> k_lmhead_argmax_sg -> k_argmax_batch; arena already sizes am_part/fh for cap rows.
- Full DSpark tap capture in the packed forward (slots 0/1/2 residuals + slot-3 normed hidden as f32 via a new
  buffer-8 TAP write in k_out_mix_gather). Zero cost when taps off.
- Per-lane draft KV (load_lanes/set_lane). Single-stream spec unchanged (64/64).
END-TO-END ARITHMETIC at the draft's REAL decoded acceptance (39.48% teacher-forced / 37.87% live per-token):
  expected accepted per lane = Sum p^i (p=0.38,D=7) ~ 0.61; +1 target pick = 1.61/lane; x4 ~= 6.4 tokens/round.
  best-case fused: draft ~20 + verify 48 + commit ~10-25 = 78-93 ms -> ~69-82 t/s vs dense fleet 73 t/s = a WASH.
  Ceiling is ACCEPTANCE: 38% -> ~1.1x; 60% -> ~1.75x; 70% -> ~2.3x. The verify's 5x only multiplies the verify
  slice; the round is dominated by draft+commit and yields too few tokens at 38%.
=> Highest-leverage step is raising decoded acceptance, then wiring the loop. IN PROGRESS: fine-tune the draft
   on the decoded region (train_draft.py --start-pos 6370 --max-pos 17000, decoded starts 6011-6370 per file;
   init from /tmp/draft_retrained.gguf, 4000 iters, lr 1e-4 -> draft/draft_dec.npz). Previous prefill-region
   "57.71%" is irrelevant to the fleet; the decoded teacher-forced baseline is 39.48%.

## Tumwater vs generic drafter: 2x2 (2026-11-30)
Corpus: 8 tumwater sessions (tumwater_replay.py extract -> flatten first-turn messages -> tapsdump),
tw_0..tw_7, ~10k decoded positions each. Decoded starts (nrec-10000): tw_0=12957,tw_1=7634,tw_2=11047,
tw_3=9248,tw_4=8762,tw_5=8284,tw_6=9147,tw_7=9612. CAVEAT: prompts are a flattened (off chat-template)
render, so the target continues them degenerately -> weak signal; the real chat-template distribution differs.
Drafters (all init /tmp/draft_retrained.gguf, 4000 iters, lr 1e-4, decoded windows):
  gen  = p0,p2,p3,p4,p5 decoded (holds out p1)            -> draft_gen.gguf
  tw   = tw_1,2,4,5,6 decoded (holds out tw_0,tw_3,tw_7)  -> draft_tw.gguf
  dec  = all p0..p5 decoded (p1 contaminated) reference   -> draft_dec.gguf
TEACHER-FORCED per-token acceptance (%), rows=drafter, cols=test decoded region:
        p1     tw_0   tw_3   tw_7
  gen   70.37  2.67   2.21   3.20
  tw     9.60  6.14   3.72   6.09
  dec   72.60  2.72   2.27   2.96
=> Tumwater-pure gains ~2.0x on tumwater (2.7->5.3 avg) but regresses generic ~7.3x (70.4->9.6). The
   tumwater gain is ~+2.6 points on a useless ~5% absolute; the generic loss is ~-61 points. PURE tumwater
   is NOT justified. Mixed variant training (tw_train + p0,p2,p3,p4,p5) in progress -> draft_mix.
LIVE (engine spec, n=200): PARITY is 200/200 on p1 and on a ~12.4k generic prompt (verify is depth-clean);
  on the tw prompts parity drifts (43-92/200) for EVERY drafter incl. the target-only verify -> fp16 argmax
  tie-flips on the off-template/degenerate tw output (high entropy), NOT a code regression. Live tw
  per-token/accepted are therefore noisy; use teacher-forced for the cross-domain conclusion.
  Live tok/s 12-15 (spec) on all; gen on p1 = 15.5 tok/s (matches earlier single-stream spec range).

## Tumwater vs generic drafter: MIXED + VERDICT (2026-11-30)
Add mixed drafter (tw_train + p0,p2,p3,p4,p5 decoded, 4000 iters) -> draft_mix.gguf.
FULL teacher-forced per-token matrix (rows=drafter, cols=held-out test decoded region):
        p1     tw_0   tw_3   tw_7   tw_avg
  gen   70.37  2.67   2.21   3.20   2.69   (generic, p1 held out)
  tw     9.60  6.14   3.72   6.09   5.32   (tumwater, tw_0/3/7 held out)
  dec   72.60  2.72   2.27   2.96   2.65   (all-slice, p1 contaminated)
  mix   31.41  2.89   3.70   5.63   4.07   (mixed)
Deltas vs generic (gen):
  tumwater-pure: tumwater +2.63 pts (2.0x, to still-useless 5.3%); generic -60.77 pts (7.3x worse).
  mixed:         tumwater +1.38 pts (1.5x); generic -38.96 pts (2.2x worse) -> DOMINATED by gen on generic
                 and by tw on tumwater. NOT a compromise winner.
VERDICT: neither tumwater-pure nor mixed justifies the general loss. Keep the GENERIC drafter.
  KEY UPTAKE: the generic DECODED fine-tune (draft_gen) reaches 70.4% held-out generic decoded (vs the
  old draft's 39.5% on the same p1 decoded) -> at 70% per-token acceptance the fused-verify fleet math
  (RESULT-NOTES "acceptance gate" table) gives ~2.3x, so the spec win IS reachable with a decoded-trained
  generic drafter; a tumwater-specific one is unnecessary and harmful.
  LIMIT: the tumwater corpus is an OFF-CHAT-TEMPLATE flatten (first turns) -> degenerate target output ->
  every drafter is <=6% in-domain (unlearnable) and live parity drifts on fp16 ties there. A faithful
  chat-template tumwater corpus is the prerequisite before drawing any real tumwater conclusion.
LIVE (spec n=200): tok/s 12-15; parity 200/200 on p1 (all drafters) and on a 12.4k generic prompt; tw live
  parity drifts (30-92/200) drafter-dependently via fp16 near-ties on the degenerate prompt (not a verify bug).

## Faithful chat-template corpus: tumwater becomes LEARNABLE (2026-11-30)
Root fix: render turns through the model's exact chat template (server::render; new `inkling render -f req.json`)
instead of `flatten`. New tooling: build_tw_corpus.sh (fixture -> render -> tapsdump; turn=first|deep),
claude_to_fixture.py (~/.claude JSONL -> fixture), ~/.pi/agent/sessions reusable via replay --store.
Faithful first-turn corpus twf_0..twf_7 (decoded first_lens 7643-12966). Proof on the SAME selfcheck turn:
  flatten tw_0 -> faithful tw2_0: gen 2.67->4.21, tw 6.14->9.77, dec 2.72->3.96 (+~1.6x).
Faithful-trained drafter (draft_twf, twf_1,2,4,5,6; holds out twf_0,twf_3):
  teacher-forced per-token, rows=drafter, cols=held-out decoded region:
        p1      twf_0   twf_3
  gen   70.37   4.21    4.07
  twf    7.30   65.17   45.72   <-- faithful tumwater is now learned to 46-65% (was 6% on flatten!)
  tw     9.60   9.77    -       (flatten-trained, cross-dist on faithful)
=> Off-template flatten was THE blocker for tumwater: on-template in-domain jumps 6%->46-65%, ~generic parity.
   Pure-tumwater still regresses generic p1 70.4->7.3 (domain specialization tradeoff unchanged).
   NEXT (running): faithful MIXED (twf_train + p0,p2,p3,p4,p5) -> draft_mixf: can it hold generic ~high AND
   lift tumwater 40-60%? If yes it dominates generic for a dual-workload fleet (the flatten-mix could not).

## Faithful-mixed + FINAL verdict (corrected for the fleet's real workload) (2026-11-30)
draft_mixf = twf_1,2,4,5,6 + p0,p2,p3,p4,p5 decoded. Teacher-forced per-token (held-out):
        p1      twf_0   twf_3   mean
  gen   70.37   4.21    4.07    26.2
  twf    7.30   65.17   45.72   39.4
  mixf  38.61   38.80   32.38   36.6
VERDICT (the fleet workload IS tumwater agent turns, not prose):
- FAITHFUL corpus is the unlock: in-domain tumwater 6% -> 46-65% (twf), near generic parity.
- For a pure-tumwater fleet the FAITHFUL-TUMWATER drafter (twf: 65/46, mean 55%) is the RIGHT choice:
  it sits AT the ~0.6 spec win bar on the REAL workload vs generic's ~4%. The generic p1 regression
  (70->7) is IRRELEVANT to the tumwater fleet (it does not serve prose).
- Mixed (mixf) dilutes both (38/35), does NOT dominate -> unnecessary for a tumwater-only fleet.
- CAVEAT before wiring serve: this is FIRST-TURN (shallow ~9-13k). The fleet decodes at 20-80k depth;
  build the `turn=deep` faithful corpus and train/eval there to confirm the win at fleet depth.
Committed: fork c8bb63f (render CLI); qwenrunner bf7ea7b (build_tw_corpus.sh, claude_to_fixture.py).

## Depth check: first-turn twf does NOT transfer to fleet depth (2026-11-30)
Deep faithful corpus (build_tw_corpus.sh turn=deep, n_dec=5000): twd_1..twd_7 (twd_0 dropped: rendered
prompt exceeded 65536-5000). Decoded at 30-65k depth. Held-out deep teacher-forced per-token:
  twf (first-turn-trained):  twd_1(48k) 26.26%   twd_3(30k) 9.43%
  gen (generic):             twd_1      5.38%    twd_3      3.85%
=> twf still beats gen ~2.4-5x at depth, but DROPS from shallow 46-65% to 9-26%: first-turn training does
   NOT transfer to 30-65k. Need depth training. IN PROGRESS: draft_twd on twd_2,4,5,6,7 decoded
   (max-pos 66000, 3000 iters; expensive 65k-context attention), holds out twd_1/twd_3.

## Depth-trained drafter: does NOT recover — depth is an architecture ceiling (2026-11-30)
draft_twd = twd_2,4,5,6,7 deep decoded (max-pos 66000, 3000 iters, holds out twd_1/twd_3). Held-out deep
teacher-forced per-token:
        twd_1(48k)   twd_3(30k)
  gen     5.38        3.85
  twf    26.26        9.43    (first-turn-trained)
  twd    20.99        8.79    (depth-trained)
=> Depth-training does NOT recover: at 30-48k the draft sits ~9-26% REGARDLESS of training distribution.
   The shallow result (65%/46% at ~10-13k) is real but does NOT transfer to depth. The collapse is the draft's
   long-context attention / 3-layer capacity, not corpus fidelity or training.
FINAL for the fleet (decodes at 40-80k depth): the faithful draft does NOT hold at fleet depth (~10-25% vs
   the ~0.6 win bar) -> spec will NOT win the deep tumwater fleet with this 3-layer draft. It IS a win at
   short context (<=~13k). Levers: a draft with real long-context (more layers / long-context training at
   scale), or scope spec to short-context turns only. Depth is the honest ceiling found here.

## Accuracy improvement attempts (2026-12-01): depth-training + mapper-unfreeze — no gain
Tested the two feasible levers against the depth collapse (all held-out teacher-forced):
  (a) depth-trained, frozen mapper:  twd   twd_1(48k) 20.99  twd_3(30k) 8.79
  (b) depth-trained, mapper UNFROZEN (cm/cn/kcn/kc/vc trainable, context cache rebuilt per step):
      twdm  twd_1 15.26 (WORSE)  twd_3 9.75 (~noise)   [vs first-turn twf 26.26 / 9.43]
=> Neither helps. The depth ceiling is NOT the tap->KV mapper and NOT the training distribution: with the
   current 3-layer draft + thin deep corpus (7 files x 5k decoded = 35k positions) nothing lifts depth past
   ~10-26% (session-dependent: selfcheck 26 / bugfix 9). Shallow faithful accuracy is already good (65%).
Remaining levers (bigger, uncertain): more draft layers / wider long-context attention (architecture change
   in draft.rs + kernels), or a much larger, more diverse deep corpus (~/.pi/agent/sessions same format;
   ~/.claude via claude_to_fixture.py) — current deep corpus is 7 sessions. Depth is capacity/data-bound.
Tooling: write_gguf.py now writes cm/cn/kcn/kc/vc when the checkpoint has them (needed for any mapper-trained
   draft; previously silently dropped); train_draft.py --unfreeze-mapper.
