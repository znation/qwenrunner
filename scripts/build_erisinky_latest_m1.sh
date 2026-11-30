#!/usr/bin/env bash
# build_erisinky_latest_m1.sh — znation/erisinky m1-latest at the final optimized
# commit (single-stream decode + snapshot + pass-3 mask + duo/quad union MoE +
# OpenAI four-lane serve).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ERISINKY_DIR:-$HOME/opt/erisinky-latest}"
REMOTE="${ERISINKY_REMOTE:-https://github.com/znation/erisinky.git}"
BRANCH="${ERISINKY_BRANCH:-m1-latest}"

if [ ! -d "$DIR/.git" ]; then
  git clone "$REMOTE" "$DIR"
fi
cd "$DIR"
git fetch "$REMOTE" "$BRANCH"
git checkout -q -f FETCH_HEAD
# m1-latest carries the optimizations; no patch is applied.
cargo build --release
echo "built: $DIR/target/release/inkling"
