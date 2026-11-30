#!/usr/bin/env python3
"""Run a serial grid of erisinky quad benchmarks.

Each combo is a JSON object of extra environment variables. GPU runs are
serialized with an flock because experiment agents and the benchmark share one
16 GB M1 Pro.

Usage:
  scripts/grid_quad.py --bin BIN --model GGUF \
    --prompts a.txt b.txt c.txt d.txt --ctx 16384 --tokens 16 \
    --combos combos.jsonl --out grid.tsv
"""
import argparse, fcntl, hashlib, json, os, re, subprocess, sys, tempfile

def run_one(args, combo, lock, idx):
    env = os.environ.copy()
    extra = []
    model = args.model
    for k, v in combo.items():
        if k == "args":
            extra.extend(str(x) for x in v)
        elif k == "model":
            model = str(v)
        else:
            env[str(k)] = str(v)
    outdir = tempfile.mkdtemp(prefix=f"quad-{idx}-")
    outs = [os.path.join(outdir, f"out{i}.txt") for i in range(4)]
    cmd = [args.bin, "quad", "-m", model, "-c", str(args.ctx),
           "-f", args.prompts[0], "-f2", args.prompts[1],
           "-f3", args.prompts[2], "-f4", args.prompts[3],
           "-n", str(args.tokens), "--greedy",
           "--out1", outs[0], "--out2", outs[1],
           "--out3", outs[2], "--out4", outs[3]] + extra
    with open(lock, "a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        p = subprocess.run(cmd, env=env, text=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, timeout=args.timeout)
    err = p.stderr
    def grab(pat, cast=float):
        m = re.search(pat, err)
        return cast(m.group(1)) if m else None
    prefill = grab(r"\[quad\] prefill .*? in ([0-9.]+) s")
    agg = grab(r"\[quad\] aggregate ([0-9.]+) tok/s")
    step = grab(r"\(([0-9.]+) ms per 4-token step")
    kv = grab(r"K/V ([0-9]+) MiB")
    h = hashlib.md5()
    for f in outs:
        with open(f, "rb") as fh:
            h.update(fh.read())
    if "failed: status" in err:
        p.returncode = 1
    return dict(combo=json.dumps(combo, sort_keys=True), rc=p.returncode,
                prefill_s=prefill, agg_tps=agg, step_ms=step, kv_mib=kv,
                out_md5=h.hexdigest(), stderr=err.strip().splitlines()[-3:])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs=4, required=True)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--combos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock", default="/tmp/inkling_gpu.lock")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--warm", action="store_true")
    args = ap.parse_args()

    combos = [json.loads(x) for x in open(args.combos) if x.strip()]
    if args.warm:
        # Compile the Metal source and warm the model once outside the grid.
        with open(args.lock, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            subprocess.run([args.bin, "run", "--raw", "--greedy", "-m", args.model,
                            "-c", "1024", "-p", "warmup", "-n", "2"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=600)
    rows = []
    for i, c in enumerate(combos):
        r = run_one(args, c, args.lock, i)
        rows.append(r)
        print(f"{i+1}/{len(combos)} {r['agg_tps']} t/s {r['step_ms']} ms "
              f"prefill={r['prefill_s']} s kv={r['kv_mib']} MiB rc={r['rc']} {r['combo']}",
              flush=True)
        if r["rc"] != 0:
            print("\n".join(r["stderr"]), file=sys.stderr)
    keys = ["combo", "rc", "prefill_s", "agg_tps", "step_ms", "kv_mib", "out_md5"]
    with open(args.out, "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join("" if r[k] is None else str(r[k]) for k in keys) + "\n")
    print(f"wrote {args.out}")

if __name__ == "__main__":
    main()
