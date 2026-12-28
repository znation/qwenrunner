#!/usr/bin/env python3
"""Replay ONE recorded coding session, turn by turn, against an OpenAI-compatible server.

The single-user counterpart of tumwater_replay.py (which runs four sessions at once).
Every engine gets the same prompts: the recorded transcript is sent each turn whatever the
model answered, so only the reply text differs. Per turn it records the wait for the first
token, the decode rate, and the prompt tokens the server says it reused.

  python3 scripts/agent_session_bench.py --base-url http://127.0.0.1:8090/v1 \\
      --model Qwen4-35B-A3B --label llama.cpp --session clean --out results/x.jsonl

Reply text goes to --text-out only (it quotes the recorded project), never to --out.
Stdlib only. One server at a time.
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stream(url, a, messages, max_tokens):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": a.temperature,
            "top_p": 0.95, "top_k": 20, "seed": 1234}
    body.update(json.loads(a.extra_body))
    h = {"Content-Type": "application/json"}
    key = os.environ.get("BENCH_API_KEY")
    if key:
        h["Authorization"] = "Bearer " + key
    t0 = time.time()
    first = last = finish = None
    usage, timings, text, events = {}, {}, [], 0
    req = urllib.request.Request(url, json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("error"):
                raise RuntimeError(str(ev["error"])[:300])
            usage, timings = ev.get("usage") or usage, ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                got = [d.get("reasoning_content") or d.get("reasoning") or "", d.get("content") or ""]
                got += [json.dumps(c.get("function", {})) for c in d.get("tool_calls") or []]
                if any(got):
                    last = time.time()
                    first = first or last
                    events += 1
                    text.append("".join(got))
    det = usage.get("prompt_tokens_details") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": det.get("cached_tokens"),
            "ttft_s": round(first - t0, 3) if first else None, "wall_s": round(time.time() - t0, 3),
            "decode_s": round(last - first, 3) if first else None,
            "out_tokens": usage.get("completion_tokens"), "events": events, "finish": finish,
            "timings": {k: v for k, v in timings.items() if isinstance(v, (int, float))}}, "".join(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--fixture", default=os.path.join(ROOT, "data/tumwater_replay.json"))
    ap.add_argument("--session", default="clean", help="role of the recorded session")
    ap.add_argument("--turns", type=int, default=0, help="first N turns only (0: all)")
    ap.add_argument("--max-out", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--extra-body", default="{}")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-out", default="")
    a = ap.parse_args()
    ses = next(s for s in json.load(open(a.fixture))["sessions"] if s["role"] == a.session)
    reqs = ses["requests"][:a.turns or None]
    url, rows, t0 = a.base_url.rstrip("/") + "/chat/completions", [], time.time()
    for k, q in enumerate(reqs):
        r, text = stream(url, a, q["messages"], min(a.max_out, max(q["out"], 64)))
        r = dict(label=a.label, session=a.session, turn=k, recorded_out=q["out"], **r)
        rows.append(r)
        open(a.out, "a").write(json.dumps(r) + "\n")
        if a.text_out:
            open(a.text_out, "a").write(json.dumps({"label": a.label, "turn": k, "text": text}) + "\n")
        print("t%-2d prompt=%s cached=%s ttft=%6.1f out=%s dec=%5.1f t/s %s" % (
            k, r["prompt_tokens"], r["cached_tokens"], r["ttft_s"] or -1, r["out_tokens"],
            ((r["out_tokens"] or r["events"]) - 1) / r["decode_s"] if r["decode_s"] else 0, r["finish"]), flush=True)
    later = [r["ttft_s"] for r in rows[1:] if r["ttft_s"]]
    print("total %.0f s, first turn %.1f s, later turns' wait p50 %.1f s max %.1f s" % (
        time.time() - t0, rows[0]["ttft_s"] or -1, statistics.median(later or [0]), max(later or [0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
