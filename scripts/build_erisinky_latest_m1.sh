#!/usr/bin/env bash
# build_erisinky_latest_m1.sh — latest upstream ErisInky (4be5bed) with the
# M1 support + reusable M5 pieces (GPU-class split-K, INK_IGNORE_EOS).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ERISINKY_DIR:-$HOME/opt/erisinky-latest}"
COMMIT="${ERISINKY_COMMIT:-4be5bed}"

if [ ! -d "$DIR/.git" ]; then
  git worktree add --detach "$DIR" 2>/dev/null || git clone https://github.com/Eriskii/erisinky.git "$DIR"
fi
cd "$DIR"
git fetch --depth 1 origin "$COMMIT"
git checkout -q -f FETCH_HEAD
git apply "$ROOT/patches/erisinky-latest-m1.patch"
cargo build --release
echo "built: $DIR/target/release/inkling"
