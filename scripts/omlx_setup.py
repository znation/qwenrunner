#!/usr/bin/env python3
"""Merge the Qwen4-35B-A3B + Splash M1 setup into an oMLX config (default ~/.omlx).

Only the keys below change; everything else, the API key included, stays. Both
JSON files are first copied to <base>/backup-<time>/. Run it with oMLX stopped,
then start with ./serve.sh, which adds the memory guard.

The launcher it writes adds --max-context: oMLX sizes Splash as if every expert
had to be in memory, decides 128k cannot fit, and drops the limit.

  python3 scripts/omlx_setup.py [--base ~/.omlx] [--models-dir DIR] [--max-mem-gb 9]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET, DRAFT = "Qwen4-35B-A3B-UD-IQ1_M", "Qwen4-35B-A3B-DFlash2"


def write(path, data):
    """Replace a JSON file in one step, readable by its owner only."""
    tmp = path.with_name(path.name + ".new")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=Path.home() / ".omlx")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--splash-dir", type=Path, default=Path.home() / "opt/splash-m1-1.9.2")
    ap.add_argument("--max-mem-gb", type=float, default=9, help="Splash's Metal limit")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--kv", default="nvfp4", choices=("nvfp4", "int8", "bf16"))
    ap.add_argument("--cache-gb", type=float, default=16, help="SSD room for cached prompts")
    ap.add_argument("--idle-s", type=int, default=600, help="unload after this long without a request")
    ap.add_argument("--slots", type=int, default=2, help="requests Splash runs at once")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    base, splash = a.base.expanduser().resolve(), a.splash_dir.expanduser().resolve()
    release = splash / "splash-1.9.2-m1-arm64-macos26"
    links = {base / "models" / n: a.models_dir.expanduser().resolve() / n for n in (TARGET, DRAFT)}
    for p in [release / "install/launcher.py", *links.values()]:
        if not p.exists():
            sys.exit("not found: %s" % p)
    for link in links:
        if link.exists() and not link.is_symlink():
            sys.exit("already there and not a link: %s" % link)

    files = {n: base / n for n in ("settings.json", "model_settings.json")}
    data = {n: json.loads(p.read_text()) if p.exists() else {} for n, p in files.items()}
    if any(p.exists() for p in files.values()):
        backup = base / time.strftime("backup-%Y%m%d-%H%M%S")
        backup.mkdir(mode=0o700)
        for p in files.values():
            if p.exists():
                shutil.copy2(p, backup)
        print("backup:", backup)

    launcher = splash / "splash-m1"
    launcher.write_text(
        '#!/bin/sh\n# Written by scripts/omlx_setup.py; oMLX starts Splash through it.\n'
        'export SPLASH_DATA_DIR="%s"\n'
        'if [ "$1" = serve ]; then\n'
        '  case " $* " in *" --max-context "*) ;; *) set -- "$@" --max-context %d ;; esac\n'
        'fi\nexec "%s" -s "%s" "$@"\n'
        % (splash / "data", a.ctx, release / "python/bin/python3", release / "install/launcher.py"))
    launcher.chmod(0o755)

    s = data["settings.json"]
    s.setdefault("version", "1.0")
    for section, values in {
        # Starting from the app would skip mac_guard.py; serve.sh starts it.
        "server": {"port": a.port, "auto_start_on_launch": False},
        # oMLX's own ceiling, a second limit beside mac_guard.py.
        "memory": {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": a.max_mem_gb + 2},
        "integrations": {
            "splash_path": str(launcher), "splash_kv_format": a.kv, "splash_activations": "auto",
            "splash_max_memory_gb": a.max_mem_gb, "splash_ssd_cache_gb": a.cache_gb,
            "splash_max_concurrent_requests": a.slots},
    }.items():
        old = s.setdefault(section, {})
        for k, v in values.items():
            if old.get(k) != v:
                print("  %s.%s: %s -> %s" % (section, k, old.get(k), v))
            old[k] = v
    m = data["model_settings.json"]
    m.setdefault("version", 4)
    m.setdefault("models", {}).setdefault(TARGET, {}).update(
        model_alias="Qwen4-35B-A3B", external_engine="splash", is_default=True, max_context_window=a.ctx,
        ttl_seconds=a.idle_s or None, temperature=1.0, top_p=0.95, top_k=20, min_p=0.01)
    for link, to in links.items():
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(to)
        print("  link:", link, "->", to)
    for n, p in files.items():
        write(p, data[n])
    print("done:", base)


if __name__ == "__main__":
    main()
