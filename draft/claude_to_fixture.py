#!/usr/bin/env python3
"""Convert Claude Code session JSONL(s) to a tumwater-replay-style fixture for faithful corpus building.

Usage: claude_to_fixture.py <claude_jsonl_or_dir> [--out data/claude_replay.json] [--max-turns N]

Output: {"sessions":[{ "role": <projdir>, "requests":[{"messages":[openai...], "effort": <xhigh|high|...>}] }]}
Each request point is a snapshot of the conversation up to (not incl.) an assistant message, so it is the
prompt the model was given. Render it with `inkling render` (server::render) then tapsdump for a faithful
chat-template corpus. System-reminder / attachment / queue-operation / meta records are dropped.
"""
import json, os, sys, glob

def blocks_to_openai(rec, hist):
    m = rec.get("message") or {}
    role = m.get("role")
    c = m.get("content")
    if role == "assistant":
        texts, calls = [], []
        if isinstance(c, str):
            texts.append(c)
        else:
            for b in c or []:
                t = b.get("type")
                if t == "text": texts.append(b.get("text", ""))
                elif t == "thinking" and b.get("thinking"): texts.append("")  # drop thinking body (clients strip it)
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name", "tool"),
                                               "arguments": json.dumps(b.get("input") or {})}})
        msg = {"role": "assistant", "content": "\n".join(x for x in texts if x)}
        if calls: msg["tool_calls"] = calls
        return msg
    # user / tool result
    if isinstance(c, str):
        return {"role": "user", "content": c}
    outs = []
    for b in c or []:
        if b.get("type") == "tool_result":
            cc = b.get("content")
            if isinstance(cc, list):
                cc = "\n".join(x.get("text", "") for x in cc if isinstance(x, dict))
            outs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": str(cc)})
        elif b.get("type") == "text":
            outs.append({"role": "user", "content": b.get("text", "")})
    return outs  # may be a list

def convert_file(path):
    hist, reqs = [], []
    for line in open(path):
        try: r = json.loads(line)
        except ValueError: continue
        if r.get("type") not in ("user", "assistant"): continue
        m = r.get("message") or {}
        if r.get("type") == "assistant":
            reqs.append({"messages": [dict(x) for x in hist], "effort": r.get("effort")})
        out = blocks_to_openai(r, hist)
        if isinstance(out, list): hist.extend(out)
        elif out: hist.append(out)
    return reqs

def main():
    src = sys.argv[1]
    out = "data/claude_replay.json"
    max_turns = None
    for i, a in enumerate(sys.argv):
        if a == "--out": out = sys.argv[i+1]
        if a == "--max-turns": max_turns = int(sys.argv[i+1])
    files = sorted(glob.glob(os.path.join(src, "**", "*.jsonl"), recursive=True)) if os.path.isdir(src) else [src]
    sessions = []
    for f in files:
        reqs = convert_file(f)
        if len(reqs) < 2: continue
        if max_turns: reqs = reqs[:max_turns]
        proj = os.path.basename(os.path.dirname(f))
        sessions.append({"role": proj, "file": os.path.basename(f), "requests": reqs})
    json.dump({"sessions": sessions}, open(out, "w"), separators=(",", ":"))
    print("claude_to_fixture: %d sessions (%d requests) -> %s" % (len(sessions), sum(len(s["requests"]) for s in sessions), out))

if __name__ == "__main__":
    main()
