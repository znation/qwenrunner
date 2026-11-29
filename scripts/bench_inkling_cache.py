#!/usr/bin/env python3
"""Cache-reuse sweep for the Inkling serving path.

Tests what llama.cpp's prompt-cache machinery actually saves on the
Inkling path, per request shape:

  req1  scaffold + fileA + question   (cold prefill — the baseline cost)
  req2  scaffold + fileB + question   (shared PREFIX — plain prompt cache)
  req3  fileB + scaffold + question   (shared MIDDLE — needs --cache-reuse
                                       chunk shifting, not prefix matching)
  req4  scaffold + fileA + question   (exact repeat — full cache hit)

Arms: cache-reuse 0 (shipped default), 32, 512. Raw rows append to
results/inkling_cache.jsonl.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8085
OUT = os.path.join(ROOT, "results", "inkling_cache.jsonl")
MODEL = os.path.join(ROOT, "models", "Inkling-2-Mini-IQ4_NL.gguf")
CORPUS = os.path.join(ROOT, "data", "ppl_corpus.txt")

os.environ["PATH"] = os.path.join(ROOT, "tools/local/usr/bin") + ":" + os.environ["PATH"]
os.environ["LD_LIBRARY_PATH"] = (os.path.join(ROOT, "build/bin") + ":"
                                 + os.path.join(ROOT, "tools/local/usr/lib/x86_64-linux-gnu")
                                 + ":" + os.environ.get("LD_LIBRARY_PATH", ""))

words = open(CORPUS, encoding="utf-8", errors="replace").read().split()
SCAFFOLD = " ".join(words[0:2600])          # ~3.5k tokens: the agent scaffold analog
FILE_A = " ".join(words[7000:7700])         # ~1k tokens, region 1
FILE_B = " ".join(words[14000:14700])       # ~1k tokens, region 2 (disjoint routing)

REQS = [
    ("req1_cold_scaffold_fileA", f"{SCAFFOLD}\n\nFILE A:\n{FILE_A}\n\nSummarize FILE A in one word."),
    ("req2_prefix_fileB",        f"{SCAFFOLD}\n\nFILE B:\n{FILE_B}\n\nSummarize FILE B in one word."),
    ("req3_middle_fileB",        f"FILE B:\n{FILE_B}\n\n{SCAFFOLD}\n\nSummarize FILE B in one word."),
    ("req4_repeat_fileA",        f"{SCAFFOLD}\n\nFILE A:\n{FILE_A}\n\nSummarize FILE A in one word."),
]


def start_server(reuse):
    subprocess.run(["pkill", "-f", f"--port {PORT}"], capture_output=True)
    time.sleep(2)
    cmd = [os.path.join(ROOT, "build/bin/llama-server"),
           "-m", MODEL, "-a", "bench", "-c", "65536", "-t", "8", "-np", "1",
           "-dev", "none", "-ngl", "0", "-cmoe", "--fit", "off",
           "-lm", "mmap", "-b", "2048", "-ub", "128",
           "-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on", "--jinja",
           "--reasoning-effort", "low",
           "--host", "127.0.0.1", "--port", str(PORT)]
    if reuse > 0:
        cmd += ["--cache-reuse", str(reuse)]
    log = open(os.path.join(ROOT, "logs", f"bench_cache_reuse{reuse}.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 240:
        r = subprocess.run(["curl", "-sf", f"http://127.0.0.1:{PORT}/health"],
                           capture_output=True, timeout=2)
        if r.returncode == 0:
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"server exited: see logs/bench_cache_reuse{reuse}.log")
        time.sleep(2)
    proc.terminate()
    proc.wait()
    raise RuntimeError("server did not become healthy in 240 s")


def completion(prompt):
    body = json.dumps({"prompt": prompt, "n_predict": 24, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    t = resp["timings"]
    return {"wall_s": round(time.time() - t0, 2),
            "prompt_n": t["prompt_n"],
            "prompt_ms": round(t["prompt_ms"], 1),
            "prompt_ts": round(t["prompt_n"] / (t["prompt_ms"] / 1000), 2) if t["prompt_ms"] else 0.0,
            "content_head": (resp.get("content") or "")[:40]}


def run_arm(reuse):
    proc = start_server(reuse)
    try:
        # warm-up: page in the mmap'd experts once (tiny prompt)
        completion("2 + 2 =")
        for label, prompt in REQS:
            row = {"reuse": reuse, "req": label, **completion(prompt)}
            print(json.dumps(row), flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(4)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    arms = [int(a) for a in sys.argv[1:]] or [0, 32, 512]
    for reuse in arms:
        print(f"=== cache-reuse {reuse} ===", flush=True)
        run_arm(reuse)
    print("=== done ===")
