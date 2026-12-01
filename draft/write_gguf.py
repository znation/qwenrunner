#!/usr/bin/env python3
"""Write retrained dflash weights back into a copy of the original draft GGUF, in place.

The engine's draft loader (draft.rs) fixes all tensor shapes/types, so a retrained checkpoint with
identical shapes slots straight into the original file at the same byte offsets. We only overwrite
the TRAINED tensors (block + markov + masks + norms); the frozen tap->KV mapper (ctx_mix/ctx_norm/
attn_k_ctx_norm/attn_k_ctx/attn_v_ctx) keeps its original bytes.

Quantization matches the engine's readers:
  Q8_0 : per-32 block, d = max_abs/127, q = round(x/d), stored as (half d)(int8 q[32])  [34 B]
  BF16 : top 16 bits of the f32  (w1/w2/joint_proj)
  F32  : norms / masks / markov_ctx_norm / token_embd_norm / output_norm
Dims in GGUF are ne=[k, rows] (row-major).
"""
import argparse, os, struct, sys
import numpy as np

NAME = {
    'a0': 'blk.0.attn_norm.weight', 'a1': 'blk.1.attn_norm.weight', 'a2': 'blk.2.attn_norm.weight',
    'f0': 'blk.0.ffn_norm.weight', 'f1': 'blk.1.ffn_norm.weight', 'f2': 'blk.2.ffn_norm.weight',
    'qn0': 'blk.0.attn_q_norm.weight', 'qn1': 'blk.1.attn_q_norm.weight', 'qn2': 'blk.2.attn_q_norm.weight',
    'kn0': 'blk.0.attn_k_norm.weight', 'kn1': 'blk.1.attn_k_norm.weight', 'kn2': 'blk.2.attn_k_norm.weight',
    'wq0': 'blk.0.attn_q.weight', 'wq1': 'blk.1.attn_q.weight', 'wq2': 'blk.2.attn_q.weight',
    'wk0': 'blk.0.attn_k.weight', 'wk1': 'blk.1.attn_k.weight', 'wk2': 'blk.2.attn_k.weight',
    'wv0': 'blk.0.attn_v.weight', 'wv1': 'blk.1.attn_v.weight', 'wv2': 'blk.2.attn_v.weight',
    'wo0': 'blk.0.attn_output.weight', 'wo1': 'blk.1.attn_output.weight', 'wo2': 'blk.2.attn_output.weight',
    'wg0': 'blk.0.ffn_gate.weight', 'wg1': 'blk.1.ffn_gate.weight', 'wg2': 'blk.2.ffn_gate.weight',
    'wu0': 'blk.0.ffn_up.weight', 'wu1': 'blk.1.ffn_up.weight', 'wu2': 'blk.2.ffn_up.weight',
    'wd0': 'blk.0.ffn_down.weight', 'wd1': 'blk.1.ffn_down.weight', 'wd2': 'blk.2.ffn_down.weight',
    'token_embd_norm': 'token_embd_norm.weight', 'output_norm': 'output_norm.weight',
    'mask': 'mask_embd.weight', 'markov_ctx_mix': 'markov_ctx_mix.weight',
    'markov_ctx_norm': 'markov_ctx_norm.weight', 'w1': 'markov_w1.weight',
    'w2': 'markov_w2.weight', 'joint': 'joint_proj.weight',
    'cm0': 'blk.0.ctx_mix.weight',
    'cn0': 'blk.0.ctx_norm.weight',
    'kcn0': 'blk.0.attn_k_ctx_norm.weight',
    'kc0': 'blk.0.attn_k_ctx.weight',
    'vc0': 'blk.0.attn_v_ctx.weight',
    'cm1': 'blk.1.ctx_mix.weight',
    'cn1': 'blk.1.ctx_norm.weight',
    'kcn1': 'blk.1.attn_k_ctx_norm.weight',
    'kc1': 'blk.1.attn_k_ctx.weight',
    'vc1': 'blk.1.attn_v_ctx.weight',
    'cm2': 'blk.2.ctx_mix.weight',
    'cn2': 'blk.2.ctx_norm.weight',
    'kcn2': 'blk.2.attn_k_ctx_norm.weight',
    'kc2': 'blk.2.attn_k_ctx.weight',
    'vc2': 'blk.2.attn_v_ctx.weight',

}
FU8 = ['a', 'f', 'qn', 'kn', 'markov_ctx_mix', 'markov_ctx_norm', 'output_norm', 'token_embd_norm', 'mask', 'cm', 'cn', 'kcn']
Q8 = ['wq', 'wk', 'wv', 'wo', 'wg', 'wu', 'wd']
BF16 = ['w1', 'w2', 'joint']

def quant_q8(x):
    """x [rows,k] fp32 -> Q8_0 bytes (row-major): per-32 block half-d + 32 int8."""
    rows, k = x.shape
    rb = (k // 32) * 34
    out = np.zeros(rows * rb, np.uint8)
    for r in range(rows):
        row = x[r]
        for b in range(k // 32):
            blk = row[b * 32:(b + 1) * 32]
            d = float(np.max(np.abs(blk))) / 127.0 if np.max(np.abs(blk)) > 0 else 0.0
            q = np.clip(np.round(blk / d) if d > 0 else 0, -127, 127).astype(np.int8) if d > 0 else np.zeros(32, np.int8)
            o = r * rb + b * 34
            out[o:o + 2] = np.array([d], np.float16).view(np.uint8)
            out[o + 2:o + 34] = q.view(np.uint8)
    return out.tobytes()

def to_bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--src', default=os.path.expanduser('~/opt/erisinky-fork/draft/dspark-Inkling-2-Mini-Q8_0.gguf'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P = np.load(a.npz)
    src = open(a.src, 'rb').read()

    # build the tensor-offset table from the src GGUF via the engine's gvmeta output (parsed here lazily)
    # we reuse offsets recorded in draft.meta.txt (generated earlier): tensor off is the FILE offset.
    import re
    offs = {}
    for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'draft.meta.txt')):
        line = line.strip()
        if line.startswith('T '):
            m = re.match(r'T (\S+) ty=(\d+) ne=(\[.*\]) off=(\d+)', line)
            offs[m.group(1)] = (int(m.group(2)), eval(m.group(3)), int(m.group(4)))

    writes = []
    for key, gname in NAME.items():
        if key not in P:
            print(f'  skip {key} (not in checkpoint)')
            continue
        x = P[key].astype(np.float32)
        ty, ne, off = offs[gname]
        # expand dims to [rows, k]
        ne = tuple(ne)
        if len(ne) == 1:
            x = x.reshape(ne)
        else:
            x = x.reshape((ne[1], ne[0]))   # [rows, k]
        print(f'  >> {key} -> {gname}: npz={P[key].shape} ne={tuple(ne)} x={x.shape}', flush=True)
        stem = key.rstrip('0123456789')
        if key in BF16:
            blob = to_bf16(x.reshape(-1)); nbytes = x.size * 2
        elif stem in FU8:
            # f32 (norms/masks/markov norms); w1/w2/joint are handled above as bf16
            blob = x.astype(np.float32).tobytes(); nbytes = x.size * 4
        else:
            try:
                blob = quant_q8(x); nbytes = len(blob)
            except Exception as e:
                print(f'!! QUANT FAILED on key={key} gname={gname} stem={stem} x={x.shape} ne={tuple(ne)}: {e}')
                raise
        writes.append((gname, off, blob, nbytes))
        print(f'  >> write {gname} {nbytes}B')

    out = bytearray(src)
    for gname, off, blob, nbytes in writes:
        if off + nbytes > len(out):
            print(f'!! {gname}: offset {off}+{nbytes} exceeds file {len(out)}'); sys.exit(1)
        out[off:off + nbytes] = blob
    with open(a.out, 'wb') as f:
        f.write(out)
    print(f'wrote {a.out} ({len(out)} B, {len(writes)} tensors)')

if __name__ == '__main__':
    main()