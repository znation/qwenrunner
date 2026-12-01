#!/usr/bin/env python3
"""DSpark (dflash) draft trainer/evaluator, faithful to the erisinky engine.

Block drafter: 3-layer transformer (DE=2304, 24q/8kv heads, DHD=128, DFF=9216) reading the
TARGET's 4 tap rows (visits 5/23/41/48) at the anchor position, running an 8-row block
[anchor-emb | 7 masks], then a recurrent Markov head:

  cache (FROZEN, matches inference): per layer ix = rms_norm(Σ softmax(ctx_mix)·taps, ctx_norm)
      K = rms_per_head(wkc(ix), kc_norm) + rope;  V = wvc(ix)
  block: x[0]=rms(emb(anchor), token_embd_norm); x[1..7]=mask; 3 layers
      (non-causal attn over prefix cache + block rows; block-K rms'd TWICE with k_norm (engine
      quirk); ffn silu(gate)*up)  ->  hidden = rms(x, output_norm)
  base: hidden @ target lm_head (Q6_K, 201024 rows; argmax over 200058)
  markov: state=0; link j=1..7: w1=w1[prev]; joint=[state|w1|hidden[j]|ring[p]] -> jout (no bias);
      state = c+g*(state-c); m=tanh(jout[512:]); bias=w2@m; logits=softcap*tanh((base+bias)/softcap)
  trained: block + markov + masks + norms; frozen: tap->KV mapper, lm_head, emb.
"""
import argparse, math, os, struct, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

DE, DH, DHK, DHD, DFF, DBLK = 2304, 24, 8, 128, 9216, 8
DRANK, DVOCAB = 256, 200058
EPS, SOFTCAP = 1e-6, 30.0
SWA = [True, False, True]
KQS = 1.0 / math.sqrt(DHD)
NCAP = 1025            # training cap on attention rows (swa window; layer 1 follows it in training)

def parse_meta(path):
    kv, ts = {}, {}
    for line in open(path):
        line = line.strip()
        if line.startswith("KV "):
            k, _, v = line[3:].partition("=")
            kv[k] = v
        elif line.startswith("T "):
            import re
            m = re.match(r'T (\S+) ty=(\d+) ne=(\[.*\]) off=(\d+)', line)
            ts[m.group(1)] = (int(m.group(2)), eval(m.group(3)), int(m.group(4)))
    return kv, ts

def bf16_to_f32(u16):
    return (np.asarray(u16, np.uint16).astype(np.uint32) << 16).view(np.float32)

def dequant_q8(m, off, rows, k):
    rb = (k // 32) * 34
    out = np.zeros((rows, k), np.float32)
    for b in range(k // 32):
        d = np.frombuffer(m, np.float16, rows, off + b * 34 + 0)[:, None] if False else None
    # vectorised: read scales row-major
    for r in range(rows):
        bb = off + r * rb
        for b in range(k // 32):
            d = float(np.frombuffer(m, np.float16, 1, bb + b * 34)[0])
            q = np.frombuffer(m, np.int8, 32, bb + b * 34 + 2)
            out[r, b * 32:(b + 1) * 32] = q.astype(np.float32) * d
    return out

def dequant_q4k(m, off, rows, k):
    rb = (k // 256) * 144
    out = np.empty((rows, k), np.float32)
    v = np.arange(256)
    pair, l = v // 64, v % 64
    sub = pair * 2 + (l >= 32)
    qidx = pair * 32 + (l & 31)
    sc_i = sub.copy(); mn_i = np.clip(sub + 4, 0, 11)
    for r in range(rows):
        bb = off + r * rb
        for b in range(k // 256):
            base = bb + b * 144
            d = float(np.frombuffer(m, np.float16, 1, base)[0])
            dmin = float(np.frombuffer(m, np.float16, 1, base + 2)[0])
            sc16 = np.frombuffer(m, np.uint8, 12, base + 4)
            qs = np.frombuffer(m, np.uint8, 128, base + 16)
            q = qs[qidx]
            qv = np.where(l >= 32, (q >> 4) & 0xF, q & 0xF)
            s1 = sc16[sub] & 63
            s2 = (sc16[sub + 4] & 0xF) | ((sc16[sub - 4] >> 6) << 4)
            m1 = sc16[sc_i + 4] & 63
            m2 = (sc16[sc_i + 4] >> 4) | ((sc16[sc_i] >> 6) << 4)
            sc = np.where(sub < 4, s1, s2)
            mn = np.where(sub < 4, m1, m2)
            out[r, b * 256:(b + 1) * 256] = d * sc * qv - dmin * mn
    return out

_v = np.arange(256)
_VIP, _VSUB, _VJ = _v // 128, (_v // 32) % 4, _v % 4
_VL = _v - 128 * _VIP - 32 * _VSUB
_VIQ1 = 64 * _VIP + _VL
_VIQ2 = 64 * _VIP + 32 + _VL
_VIH = 32 * _VIP + _VL
_VSC = 8 * _VIP + (_VL // 16)

def dequant_q6k(m, off, rows, k):
    rb = (k // 256) * 210
    out = np.empty((rows, k), np.float32)
    for r in range(rows):
        bb = off + r * rb
        for b in range(k // 256):
            base = bb + b * 210
            ql = np.frombuffer(m, np.uint8, 128, base)
            qh = np.frombuffer(m, np.uint8, 64, base + 128)
            sc = np.frombuffer(m, np.int8, 16, base + 192)
            d = float(np.frombuffer(m, np.float16, 1, base + 208)[0])
            sub = _VSUB
            c1 = (ql[_VIQ1] & 0xF) | ((qh[_VIH] & 0x03) << 4)
            c2 = (ql[_VIQ2] & 0xF) | ((qh[_VIH] & 0x0C) << 2)
            c3 = (ql[_VIQ1] >> 4)  | ((qh[_VIH] & 0x30) << 0)
            c4 = (ql[_VIQ2] >> 4)  | ((qh[_VIH] & 0xC0) >> 2)
            code = np.where(sub == 0, c1, np.where(sub == 1, c2, np.where(sub == 2, c3, c4)))
            scale = sc[_VSC + 2 * sub]
            out[r, b * 256:(b + 1) * 256] = (code.astype(np.float32) - 32.0) * scale.astype(np.float32) * d
    return out

def load_bf16(m, off, rows, k):
    return bf16_to_f32(np.frombuffer(m, np.uint16, rows * k, off)).reshape(rows, k).copy()

def read_taps(path):
    with open(path, 'rb') as f:
        magic, de, nrec = struct.unpack('<IIQ', f.read(16))
        assert magic == 0x54534150 and de == DE
        ids = np.empty(nrec, np.uint32)
        taps = np.empty((nrec, 4, DE), np.float32)
        for i in range(nrec):
            ids[i] = struct.unpack('<I', f.read(4))[0]
            taps[i] = np.frombuffer(f.read(4 * 4 * DE), np.float32).reshape(4, DE)
        tail = np.frombuffer(f.read(8 * 4), np.uint32)
    return np.concatenate([ids, tail]).astype(np.int64), taps[:, :4, :]

# ---------------------------------------------------------------- model (P = param dict)

def model(meta_draft, meta_target, draft_gguf, target_gguf, unfreeze_mapper=False):
    """Load -> (P: trainable param tree, F: frozen dict)."""
    _, dts = parse_meta(meta_draft)
    _, tts = parse_meta(meta_target)
    dg = open(draft_gguf, 'rb').read()
    tg = open(target_gguf, 'rb').read()
    f32 = lambda n: np.frombuffer(dg, np.float32, math.prod(dts[n][1]), dts[n][2]).astype(np.float32).copy()
    q8 = lambda n: dequant_q8(dg, dts[n][2], dts[n][1][1], dts[n][1][0])
    b16 = lambda n: load_bf16(dg, dts[n][2], dts[n][1][1], dts[n][1][0])
    A = mx.array
    P = {'token_embd_norm': A(f32('token_embd_norm.weight')),
         'output_norm': A(f32('output_norm.weight')),
         'mask': A(f32('mask_embd.weight').reshape(7, DE)),
         'markov_ctx_mix': A(f32('markov_ctx_mix.weight')),
         'markov_ctx_norm': A(f32('markov_ctx_norm.weight')),
         'w1': A(b16('markov_w1.weight')),
         'w2': A(b16('markov_w2.weight')),
         'joint': A(b16('joint_proj.weight'))}
    for l in range(3):
        pre = f'blk.{l}.'
        P[f'a{l}'] = A(f32(pre + 'attn_norm.weight'))
        P[f'f{l}'] = A(f32(pre + 'ffn_norm.weight'))
        P[f'qn{l}'] = A(f32(pre + 'attn_q_norm.weight'))
        P[f'kn{l}'] = A(f32(pre + 'attn_k_norm.weight'))
        P[f'wq{l}'] = A(q8(pre + 'attn_q.weight').astype(np.float32))
        P[f'wk{l}'] = A(q8(pre + 'attn_k.weight').astype(np.float32))
        P[f'wv{l}'] = A(q8(pre + 'attn_v.weight').astype(np.float32))
        P[f'wo{l}'] = A(q8(pre + 'attn_output.weight').astype(np.float32))
        P[f'wg{l}'] = A(q8(pre + 'ffn_gate.weight').astype(np.float32))
        P[f'wu{l}'] = A(q8(pre + 'ffn_up.weight').astype(np.float32))
        P[f'wd{l}'] = A(q8(pre + 'ffn_down.weight').astype(np.float32))
    F = {'lm': A(dequant_q6k(tg, tts['output.weight'][2], tts['output.weight'][1][1], 2304).astype(np.float32)),
         'emb': A(dequant_q4k(tg, tts['token_embd.weight'][2], tts['token_embd.weight'][1][1], 2304).astype(np.float16))}
    for l in range(3):
        pre = f'blk.{l}.'
        dst = P if unfreeze_mapper else F
        dty = np.float32 if unfreeze_mapper else np.float16
        dst[f'cm{l}'] = A(f32(pre + 'ctx_mix.weight'))
        dst[f'cn{l}'] = A(f32(pre + 'ctx_norm.weight'))
        dst[f'kcn{l}'] = A(f32(pre + 'attn_k_ctx_norm.weight'))
        dst[f'kc{l}'] = A(q8(pre + 'attn_k_ctx.weight').astype(dty))
        dst[f'vc{l}'] = A(q8(pre + 'attn_v_ctx.weight').astype(dty))
    return P, F

def params_of(P):
    return [P[k] for k in sorted(P)]

def _rms(x, w):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + EPS) * w

def _rope(x, pos):
    # x [..., H, DHD]; pos = per-leading-row float array [T]
    T = x.shape[-2]
    freqs = mx.power(1e6, -2.0 * mx.arange(DHD // 2, dtype=mx.float32) / DHD)
    f = mx.expand_dims(mx.expand_dims(pos, -1) * freqs, 1)  # [T,1,64]
    c, s = mx.cos(f), mx.sin(f)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return mx.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)

def _mix(taps, w4, norm):
    e = mx.exp(w4 - mx.max(w4))
    w = e / mx.sum(e)
    return _rms(mx.sum(mx.expand_dims(w, -1) * taps, axis=1), norm)

def cache(F, taps):
    N = taps.shape[0]
    Ks, Vs = [], []
    for l in range(3):
        ix = _mix(taps, F[f'cm{l}'], F[f'cn{l}'])
        kp = ix @ mx.transpose(F[f'kc{l}'])
        vp = ix @ mx.transpose(F[f'vc{l}'])
        kp = _rope(_rms(kp.reshape(N, DHK, DHD), F[f'kcn{l}']), mx.arange(N, dtype=mx.float32))
        Ks.append(kp); Vs.append(vp.reshape(N, DHK, DHD))
    return Ks, Vs

# block forward over a chunk of blocks; P trainable. positions: ids[p] anchor; P0 = p+1.
# Returns hidden [B,8,DE] and the per-block base [B,8,DVOCAB] (fp32).
def blocks(P, F, w0, w1, ids, taps, Ks, Vs):
    B = w1 - w0
    x = mx.zeros((B * DBLK, DE))
    anchors = mx.array(ids[w0:w1]).astype(mx.uint32)
    emb_a = F['emb'][anchors].astype(mx.float32)                      # [B,DE]
    r0 = _rms(emb_a, P['token_embd_norm'])
    for bi in range(B):
        x[bi * DBLK] = r0[bi]
        x[bi * DBLK + 1: bi * DBLK + DBLK] = P['mask']
    P0f = mx.arange(B, dtype=mx.float32) + (w0 + 1)                    # base pos per block
    pos_blk = (mx.arange(B * DBLK) % DBLK).astype(mx.float32) + mx.repeat(P0f, DBLK)
    for l in range(3):
        nx = _rms(x, P[f'a{l}'])
        q = (nx @ mx.transpose(P[f'wq{l}'])).reshape(B * DBLK, DH, DHD)
        k = (nx @ mx.transpose(P[f'wk{l}'])).reshape(B * DBLK, DHK, DHD)
        v = (nx @ mx.transpose(P[f'wv{l}'])).reshape(B * DBLK, DHK, DHD)
        q = _rope(_rms(q, P[f'qn{l}']), pos_blk)
        kb = _rope(_rms(_rms(k, P[f'kn{l}']), P[f'kn{l}']), pos_blk)   # double rms (engine quirk)
        # attention: per block position p: rows 0..min(p, NCAP-1) (swa layers use the same cap in training)
        att = mx.zeros((B * DBLK, DH, DHD))
        Lt = mx.minimum(mx.arange(w0, w1, dtype=mx.int32) + 1, NCAP)
        Kp = mx.transpose(Ks[l], (1, 0, 2))                            # [8, N, 128]
        Vp = mx.transpose(Vs[l], (1, 0, 2))
        for bi in range(B):
            p = w0 + bi
            n_ctx = int(Lt[bi])
            start = (p + 1) - n_ctx
            if os.environ.get("DBG") and p > 1023:
                print(f"  [attn] l={l} p={p} Lt={int(Lt[bi])} n_ctx={n_ctx} start={start} Kp={Kp.shape} Kc={Kp[:, start:p+1].shape} Vc={Vp[:, start:p+1].shape}", flush=True)
            Kc, Vc = Kp[:, start:p + 1], Vp[:, start:p + 1]            # [8, n_ctx, 128]
            kvh = mx.arange(DH) // 3
            Kq, Vq = Kc[kvh], Vc[kvh]                                  # [24, n_ctx, 128]
            kb_loc = kb[bi * DBLK:(bi + 1) * DBLK]
            kbh = mx.transpose(kb_loc, (1, 0, 2))[kvh]                 # [24, 8, 128]
            for r in range(DBLK):
                qr = q[bi * DBLK + r][:, None, :]                      # [24,1,128]
                sc_c = mx.sum(qr * Kq, axis=-1) * KQS                   # [24, n_ctx]
                sc_b = mx.sum(qr * kbh, axis=-1) * KQS                  # [24,8]
                at = mx.softmax(mx.concatenate([sc_c, sc_b], axis=-1), axis=-1)
                wc = Kq.shape[1]
                acc = mx.sum(at[:, :wc, None] * Vq, axis=1) + mx.sum(at[:, wc:, None] * kbh, axis=1)
                att[bi * DBLK + r] = acc
        o = att.reshape(B * DBLK, DH * DHD) @ mx.transpose(P[f'wo{l}'])
        x = x + o
        fin = _rms(x, P[f'f{l}'])
        h = nn.silu(fin @ mx.transpose(P[f'wg{l}'])) * (fin @ mx.transpose(P[f'wu{l}']))
        x = x + h @ mx.transpose(P[f'wd{l}'])
    hidden = _rms(x, P['output_norm'])                                  # [B*8, DE]
    # fp32 accumulate: the 201024-dim dot can overflow fp16 (-> inf -> NaN CE). Cast lm once to fp32.
    base = (hidden @ mx.transpose(F['lm']))[:, :DVOCAB]                 # [B*8, DVOCAB]
    return hidden.reshape(B, DBLK, DE), base.reshape(B, DBLK, DVOCAB)

# markov chain per block (positions w0+i), teacher-forced unless greedy. Returns (loss, matches, valid).
def chain(P, F, i, w0, w1, ids, taps, hidden, base, greedy):
    p = w0 + i
    ctx = _mix(mx.expand_dims(mx.array(taps[p]), 0), P['markov_ctx_mix'], P['markov_ctx_norm'])[0]
    state = mx.zeros(DRANK)
    prev = int(ids[p])
    losses = []; matches = 0; valid = 0
    for j in range(1, DBLK):
        if p + j >= ids.shape[0]:
            break
        w1 = P['w1'][prev]
        joint = mx.concatenate([state, w1, hidden[i][j], ctx])
        jout = joint @ mx.transpose(P['joint'])
        g = nn.sigmoid(jout[:DRANK]); c = mx.tanh(jout[DRANK:2 * DRANK])
        state = c + g * (state - c)
        markov = mx.tanh(jout[2 * DRANK:3 * DRANK])
        bias = P['w2'] @ markov
        lj = SOFTCAP * mx.tanh((base[i][j] + bias) / SOFTCAP)
        tgt = int(ids[p + j])
        losses.append(nn.losses.cross_entropy(mx.expand_dims(lj, 0), mx.array([tgt])).mean())
        valid += 1
        if greedy:
            pred = int(mx.argmax(lj))
            matches += int(pred == tgt)
            prev = pred
        else:
            prev = tgt
    if not losses:
        return None, 0, 0
    return sum(losses) / len(losses), matches, valid

def forward(P, F, w0, w1, ids, taps, Ks, Vs, greedy):
    hidden, base = blocks(P, F, w0, w1, ids, taps, Ks, Vs)
    if os.environ.get("FOUNDNAN"):
        hn = int(mx.any(mx.any(mx.isnan(hidden))).astype(mx.int32))
        bn = int(mx.any(mx.any(mx.isnan(base))).astype(mx.int32))
        hid_inf = int(mx.any(mx.any(mx.isinf(hidden))).astype(mx.int32))
        print(f"  [nan] hidden_nan={hn} base_nan={bn} hidden_inf={hid_inf} "
              f"hmx={float(mx.max(mx.abs(hidden))):.2e} bmx={float(mx.max(mx.abs(base))):.2e}", flush=True)
    losses = []; matches = 0; valid = 0
    for i in range(w1 - w0):
        l, m, v = chain(P, F, i, w0, w1, ids, taps, hidden, base, greedy)
        if l is not None:
            losses.append(l); matches += m; valid += v
    if not losses:
        return mx.array(0.0), 0, 0
    return sum(losses) / len(losses), matches, valid

def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--draft-gguf', default=os.path.expanduser('~/opt/erisinky-fork/draft/dspark-Inkling-2-Mini-Q8_0.gguf'))
    ap.add_argument('--target-gguf', default=os.path.expanduser('~/opt/models/Inkling-2-Mini-Q4_K_M.gguf'))
    ap.add_argument('--meta-draft', default=os.path.join(here, 'draft.meta.txt'))
    ap.add_argument('--meta-target', default=os.path.join(here, 'target.meta.txt'))
    ap.add_argument('--data', action='append', default=[])
    ap.add_argument('--eval', action='store_true')
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--max-pos', type=int, default=4000, help='max positions per file used for training')
    ap.add_argument('--start-pos', type=int, default=0, help='eval/train skip the first N positions (all files)')
    ap.add_argument('--unfreeze-mapper', action='store_true', help='train the tap->context-KV mapper (cm/cn/kcn/kc/vc)')
    ap.add_argument('--starts', default='', help='comma list of per-file start positions (overrides --start-pos); aligned to --data order')
    ap.add_argument('--save', default=os.path.join(here, 'draft_retrained.npz'))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    P, F = model(a.meta_draft, a.meta_target, a.draft_gguf, a.target_gguf, a.unfreeze_mapper)
    mapper_keys = [f'{q}{l}' for q in ('cm','cn','kcn','kc','vc') for l in range(3)]
    def build_cache(Parg, taps):
        return cache({**F, **{k: Parg[k] for k in mapper_keys}}, taps)
    print(f'[draft] weights loaded in {time.time()-t0:.0f}s', flush=True)
    if not a.data:
        a.data = [p for p in ['/tmp/taps_test.bin'] if os.path.exists(p)]
    if not a.data:
        sys.exit('no --data file')
    datas = []
    _starts = [int(x) for x in a.starts.split(',')] if a.starts else None
    for _fi, p in enumerate(a.data):
        sp = _starts[_fi] if _starts is not None else a.start_pos
        ids, taps = read_taps(p)
        if a.eval:
            datas.append((p, ids, taps, (None if a.unfreeze_mapper else cache(F, taps[:min(len(ids), a.max_pos)])), sp))
        else:
            n = min(len(ids), a.max_pos)
            datas.append((p, ids[:n], taps[:n], (None if a.unfreeze_mapper else cache(F, taps[:n])), sp))
        print(f'[draft] {os.path.basename(p)}: {len(datas[-1][1])} positions', flush=True)

    if a.eval:
        tot_m = tot_v = 0
        t1 = time.time()
        for p, ids, taps, cached, sp in datas:
            N = len(ids) - 8
            for w0 in range(sp, N, a.chunk):
                w1 = min(w0 + a.chunk, N)
                Ks, Vs = (build_cache(P, taps) if a.unfreeze_mapper else cached)
                _, m, v = forward(P, F, w0, w1, ids, taps, Ks, Vs, greedy=True)
                tot_m += m; tot_v += v
        print(f'EVAL acceptance: {tot_m}/{tot_v} = {100.0*tot_m/max(tot_v,1):.2f}%  ({time.time()-t1:.0f}s)', flush=True)
        return

    def loss_fn(P_arg, w0, w1, ids, taps, Ks, Vs):
        if a.unfreeze_mapper: Ks, Vs = build_cache(P_arg, taps)
        return forward(P_arg, F, w0, w1, ids, taps, Ks, Vs, greedy=False)[0]
    lg = mx.value_and_grad(loss_fn, argnums=0)
    lr_sched = opt.linear_schedule(a.lr, a.lr * 0.1, a.iters)
    optimizer = opt.AdamW(learning_rate=lr_sched, weight_decay=0.01)
    it = 0
    t1 = time.time()
    while it < a.iters:
        for p, ids, taps, cached, sp in datas:
            N = len(ids) - 8
            Ks, Vs = (None, None) if a.unfreeze_mapper else cached
            for w0 in range(sp, N, a.chunk):
                if it >= a.iters: break
                w1 = min(w0 + a.chunk, N)
                loss, grads = lg(P, w0, w1, ids, taps, Ks, Vs)
                if os.environ.get("GD"):
                    for k in sorted(P):
                        g = grads[k]
                        gn = int(mx.any(mx.any(mx.isnan(g))).astype(mx.int32))
                        gi = int(mx.any(mx.any(mx.isinf(g))).astype(mx.int32))
                        mg = float(mx.max(mx.abs(g))) if not gn and not gi else float('nan')
                        if gn or gi or mg > 1000:
                            print(f"  [grad] {k}: nan={gn} inf={gi} max={mg:.3e}", flush=True)
                P = optimizer.apply_gradients(grads, P)         # dict tree -> updated params
                mx.eval(P, loss)
                if os.environ.get("GD"):
                    for k in ['mask', 'output_norm', 'a0', 'w1', 'joint', 'wq0']:
                        if k in P:
                            nm = int(mx.any(mx.any(mx.isnan(P[k]))).astype(mx.int32))
                            im = int(mx.any(mx.any(mx.isinf(P[k]))).astype(mx.int32))
                            print(f"  [param] {k}: nan={nm} inf={im} max={float(mx.max(mx.abs(P[k]))):.3e}", flush=True)
                if it % 25 == 0:
                    Ks2, Vs2 = build_cache(P, taps) if a.unfreeze_mapper else (Ks, Vs)
                    _, m, v = forward(P, F, w0, w1, ids, taps, Ks2, Vs2, greedy=True)
                    print(f'it {it}: loss={float(loss):.3f} acc={100.0*m/max(v,1):.0f}%  ({time.time()-t1:.0f}s)', flush=True)
                it += 1
        print(f'[draft] epoch done, {it} iters', flush=True)
    np.savez(a.save, **{k: np.array(v) for k, v in P.items() if isinstance(v, mx.array)})
    print(f'saved {a.save}', flush=True)

if __name__ == '__main__':
    main()

if os.environ.get("DBG"):
    import inspect
    _orig = globals()['blocks']
