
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
