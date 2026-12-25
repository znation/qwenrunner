#!/usr/bin/env python3
"""llama-server A/B harness: each arm is one server configuration, measured the
way serve.sh actually runs it.

Why llama-server and not llama-bench:

  * `llama-bench` sizes its context to n_prompt + n_gen + n_depth, so it never
    allocates a 128k KV cache. On a 16 GiB unified-memory Mac that cache
    (~2.3 GiB at q4_0) is what decides whether the weights fit, so a benchmark
    without it measures a configuration serve.sh cannot run.
  * `llama-bench` exposes no speculative options at all, and `--spec-type` is
    rejected by `llama-completion`.
  * `llama-server` returns structured `timings`, including `draft_n` /
    `draft_n_accepted`, which is the only way to see whether MTP drafted and
    how often its tokens were accepted.

Each arm runs the server under `scripts/guard.py`'s Monitor (wired-memory cap,
free-memory floor, critical-pressure kill, swap cap), waits for /health, issues one POST /completion with the
prompt file at temperature 0, records the timings and the memory readings, then
kills the whole process group. Arms are serialized -- never two model loads at
once on this host -- and `--reps` interleaves them so arm order cannot confound.

Arms are presets or `name=flags`:

  base          no extra flags.
  mtp           `--spec-type draft-mtp`: drafts with the MTP head built into
                the GGUF (blk.64.nextn.*; GSQ-RCO's `-mtp` files and every
                unsloth quant carry it). No sidecar file. Add `-ctkd q4_0
                -ctvd q4_0`, or the draft's own 128k cache is f16.
  mtp-sidecar   `--spec-type draft-mtp -md <--draft>`: the separate Q4_0 head.

    ./scripts/server_ab.py --model models/Qwen3.8-27B-UD-IQ3_XXS.gguf \\
        --ctx 131072 --common "-ngl 99 -fa on -ctk q4_0 -ctv q4_0" \\
        --arm base --arm mtp --arm 'ngl48=-ngl 48' --reps 2 \\
        --out results/iq3xxs_ab.jsonl

Stdlib only.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# serve.sh's layout at the time of writing; keep the two in step.
SERVE_LAYOUT = ("-fa on -ctk q4_0 -ctv q4_0 -np 2 -kvu -ngl 99 -nkvo "
                "-ot ^output=CPU -ub 256 -t 4 --cache-ram 0 --ctx-checkpoints 4")

PRESETS = {
    "base": "",
    "mtp": "--spec-type draft-mtp",
    "mtp-sidecar": "--spec-type draft-mtp -md {draft}",
}


def parse_arm(spec, args):
    if "=" in spec:
        name, flags = spec.split("=", 1)
    elif spec in PRESETS:
        name, flags = spec, PRESETS[spec]
    else:
        raise SystemExit("unknown arm %r (presets: %s, or name=flags)"
                         % (spec, ", ".join(PRESETS)))
    return name.strip(), shlex.split(flags.format(draft=args.draft))


def http_json(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port, deadline, proc):
    url = "http://127.0.0.1:%d/health" % port
    while time.time() < deadline:
        if proc.poll() is not None:
            return False, "server exited %s during load" % proc.returncode
        try:
            st = http_json(url, timeout=5)
            if st.get("status") in ("ok", "no slot available"):
                return True, None
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1.0)
    return False, "health timeout"


def run_arm(name, flags, args, prompt):
    log = os.path.join(ROOT, "logs", "server_ab-%s.log" % name)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [os.path.join(ROOT, "build", "bin", "llama-server"),
           "-m", args.model, "-c", str(args.ctx), "-t", str(args.threads),
           "--host", "127.0.0.1", "--port", str(args.port), "--seed", "42",
           "-np", "1", "-lv", "3"]
    cmd += shlex.split(args.common) + flags

    base = guard.settle()
    t0 = time.time()
    out_f = open(log, "wb")
    p = subprocess.Popen(cmd, stdout=out_f, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, cwd=ROOT,
                         start_new_session=True)
    mon = guard.Monitor(p.pid, guard.Limits.from_args(args))
    mon.start()

    rec = {"arm": name, "cmd": cmd, "model": args.model, "ctx": args.ctx,
           "common": args.common, "flags": flags, "n_predict": args.n_predict,
           "prompt_file": args.prompt_file, "prompt_chars": len(prompt),
           "baseline": base,
           "log": os.path.relpath(log, ROOT)}

    loaded = None
    timings = None
    err = None
    try:
        ok, why = wait_health(args.port, time.time() + args.load_timeout, p)
        if not ok:
            err = why
        else:
            loaded = round(time.time() - t0, 2)
            payload = {"prompt": prompt, "n_predict": args.n_predict,
                       "temperature": 0.0, "seed": 42,
                       "cache_prompt": False, "stream": False}
            g0 = time.time()
            resp = http_json("http://127.0.0.1:%d/completion" % args.port,
                             payload, timeout=args.gen_timeout)
            rec["gen_wall_s"] = round(time.time() - g0, 3)
            timings = resp.get("timings")
            rec["content_head"] = (resp.get("content") or "")[:80]
    except Exception as e:  # noqa: BLE001
        err = "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except OSError:
            pass
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        mon.finish()
        out_f.close()

    # A guard kill surfaces as a dropped connection or an early exit; name the
    # limit that fired instead.
    if mon.violation:
        err = "killed: " + mon.violation_reason
    rec["exit_code"] = p.returncode
    rec["wall_s"] = round(time.time() - t0, 3)
    rec["load_s"] = loaded
    rec["error"] = err
    rec["timings"] = timings
    rec.update(mon.result())
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return rec


def summarize(rec):
    t = rec.get("timings") or {}
    print("%-14s load=%-6s pp=%-7s tg=%-7s draft=%s/%s  gpu=%-7s wired=%-7s "
          "swap+%-6s free>=%s%% p=%s read=%-7s bg=%s%% %s" % (
              rec["arm"], rec["load_s"],
              round(t.get("prompt_per_second", 0), 2),
              round(t.get("predicted_per_second", 0), 3),
              t.get("draft_n_accepted", "-"), t.get("draft_n", "-"),
              rec["gpu_mem_peak_mib"], rec["wired_peak_mib"],
              rec["swap_delta_mib"], rec["mem_free_pct_min"],
              rec["pressure_max"], rec["disk_read_mib"], rec["bg_cpu_pct"],
              ("ERR " + rec["error"]) if rec.get("error") else ""))
    sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf")
    ap.add_argument("--draft", default="models/mtp-Qwen3.8-27B-Q4_0.gguf")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--prompt-file", default="data/long_prompt.txt")
    ap.add_argument("--prompt-chars", type=int, default=None,
                    help="use only the first N characters of --prompt-file "
                         "(data/prompt_128k.txt is ~4.24 chars/token)")
    ap.add_argument("--common", default=SERVE_LAYOUT,
                    help="llama-server flags shared by every arm (default: "
                         "serve.sh's layout, so an arm is a delta from it)")
    ap.add_argument("--arm", action="append", default=None,
                    help="preset (%s) or name=flags; repeatable" % ", ".join(PRESETS))
    ap.add_argument("--reps", type=int, default=1)
    guard.Limits.add_args(ap)
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--gen-timeout", type=float, default=7200.0)
    ap.add_argument("--keep-going", action="store_true",
                    help="continue with the next arm after one fails")
    ap.add_argument("--out", default="results/server_ab.jsonl")
    args = ap.parse_args(argv)

    prompt = open(os.path.join(ROOT, args.prompt_file)).read()
    if args.prompt_chars:
        prompt = prompt[:args.prompt_chars]
    arms = [parse_arm(a, args) for a in (args.arm or ["base", "mtp"])]
    print("baseline: %s; prompt %d chars; ctx %d"
          % (json.dumps(guard.snapshot()), len(prompt), args.ctx))

    recs = []
    for rep in range(args.reps):
        for name, flags in arms:
            rec = run_arm(name, flags, args, prompt)
            rec["rep"] = rep
            recs.append(rec)
            if args.out:
                # Flush per arm: a later hang or SIGKILL must not lose this one.
                with open(os.path.join(ROOT, args.out), "a") as f:
                    f.write(json.dumps(rec) + "\n")
            summarize(rec)
            if rec.get("error") and not args.keep_going:
                print("stopping: %s failed (%s)" % (name, rec["error"]))
                return 1

    if args.out:
        print("wrote %d records to %s" % (len(recs), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
