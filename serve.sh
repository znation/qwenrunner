#!/usr/bin/env bash
# serve.sh — oMLX with Splash M1 as its engine, serving Qwen4-35B-A3B at
# 128k on the 16 GB M1 Pro, under scripts/mac_guard.py. Settings, port and API
# key come from the oMLX config (~/.omlx), set up by scripts/omlx_setup.py.
#
# Start oMLX with this script, not from the app: the app does not run the guard.
# The previous default, llama.cpp, is this file at commit 7c30cb8.
#
#   ./serve.sh      # stop with Ctrl-C
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OMLX=/Applications/oMLX.app/Contents/MacOS/omlx-cli
BASE="$HOME/.omlx"

if [ ! -x "$OMLX" ]; then echo "serve: oMLX not found at $OMLX" >&2; exit 1; fi
read -r PORT SPLASH < <(python3 -c 'import json, sys
s = json.load(open(sys.argv[1]))
print(s["server"]["port"], s["integrations"].get("splash_path") or "")' "$BASE/settings.json" 2>/dev/null) || true
if [ ! -x "${SPLASH:-}" ]; then
  echo "serve: $BASE is not set up; run python3 scripts/omlx_setup.py" >&2
  exit 1
fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "serve: port $PORT is already in use" >&2
  exit 1
fi
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/omlx.$PORT.log"
echo "serve: oMLX + Splash M1, http://127.0.0.1:$PORT/v1  model id: Qwen4-35B-A3B  log: $LOG"
exec python3 "$ROOT/scripts/mac_guard.py" --log "$LOG" --label "serve-$PORT" -- \
  "$OMLX" serve --base-path "$BASE" --headless
