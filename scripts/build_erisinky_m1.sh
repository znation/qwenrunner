#!/usr/bin/env bash
# build_erisinky_m1.sh — the forked erisinky engine with the M1 fixes in
# patches/erisinky-m1.patch (page-aligned weight split, Q2_K/Q2_0 kernels,
# a pipe worker). Upstream is M5-validated; this fork runs the 8.3 GB
# Q2_K/Q2_0 model on 16 GB and produces correct prefill logits.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ERISINKY_DIR:-$HOME/opt/erisinky}"
COMMIT="${ERISINKY_COMMIT:-3890bd523577af0b7d438edddf62ea27b64028ec}"

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/Eriskii/erisinky.git "$DIR"
fi
cd "$DIR"
git fetch --depth 1 origin "$COMMIT"
git checkout -q -f FETCH_HEAD
if git apply --check "$ROOT/patches/erisinky-m1.patch" 2>/dev/null; then
  git apply "$ROOT/patches/erisinky-m1.patch"
else
  echo "patch already applied or does not apply cleanly; leaving the tree as is" >&2
fi
cargo build --release
echo "built: $DIR/target/release/inkling"
