#!/usr/bin/env python3
"""wait_idle.py — block until a background workload goes quiet, then exit 0.

Throughput on this Mac is shared with everything else on the SoC: CPU-resident
layers compete with the desktop for the 8 performance cores, and a spilled model
competes with any other disk reader for the SSD. A background job (Spotlight
indexing, a download, a build) therefore makes arms incomparable. Watching for a
process to *disappear* is not enough -- watch its CPU instead.

    python3 scripts/wait_idle.py --system --idle-cores 1.5 --hold 30 && ./scripts/bench.py ...
    python3 scripts/wait_idle.py --pattern mds_stores --hold 60

Exits 0 once the watched load has stayed below --idle-cores for --hold seconds.
Exits 1 on --timeout (default 2 h) without ever seeing an idle window.
"""

import argparse
import ctypes
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard  # noqa: E402

_PROC_ALL_PIDS = 1


def _all_pids():
    buf = (ctypes.c_int * 8192)()
    n = guard._libc.proc_listpids(_PROC_ALL_PIDS, 0, buf, ctypes.sizeof(buf))
    return [buf[i] for i in range(max(0, n) // 4) if buf[i] > 0]


def _name(pid):
    buf = ctypes.create_string_buffer(256)
    if guard._libc.proc_name(pid, buf, 256) <= 0:
        return None
    return buf.value.decode(errors="replace")


def cpu_of(pattern):
    """Return (cpu_seconds, n_procs) summed over processes named `pattern`."""
    ns = 0.0
    n = 0
    for pid in _all_pids():
        if _name(pid) != pattern:
            continue
        ru = guard._rusage(pid)
        if ru is None:
            continue
        ns += (ru.user_time + ru.system_time) * guard._TICK_NS
        n += 1
    return ns / 1e9, n


def system_cpu_s():
    """Busy CPU-seconds summed over all cores."""
    t = guard._cpu_ticks()
    return 0.0 if t is None else t[0] / float(guard._CLK_TCK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="mds_stores",
                    help="process name to watch (exact match)")
    ap.add_argument("--system", action="store_true",
                    help="watch total host CPU instead of one process name; "
                         "use when the load comes from many unrelated processes")
    ap.add_argument("--idle-cores", type=float, default=0.5)
    ap.add_argument("--hold", type=float, default=60.0,
                    help="seconds the workload must stay idle")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args()

    t0 = time.time()
    prev_t = t0
    prev_s = system_cpu_s() if args.system else cpu_of(args.pattern)[0]
    idle_since = None
    while True:
        time.sleep(args.interval)
        now = time.time()
        if args.system:
            s = system_cpu_s()
            label = "host"
        else:
            s, n = cpu_of(args.pattern)
            label = "%s (%d procs)" % (args.pattern, n)
        # A process that exits between samples drops its CPU-seconds from the
        # sum; clamp so that reads as idle rather than negative load.
        cores = max(0.0, (s - prev_s) / (now - prev_t))
        prev_s, prev_t = s, now
        if cores <= args.idle_cores:
            if idle_since is None:
                idle_since = now
            if now - idle_since >= args.hold:
                print("%s idle (%.2f cores) for %.0fs; proceeding"
                      % (label, cores, args.hold))
                return 0
        else:
            if idle_since is not None:
                print("%s resumed (%.2f cores); resetting hold" % (label, cores))
            idle_since = None
        if now - t0 > args.timeout:
            print("%s never stayed under %.2f cores for %.0fs within %.0fs"
                  % (label, args.idle_cores, args.hold, args.timeout))
            return 1


if __name__ == "__main__":
    sys.exit(main())
