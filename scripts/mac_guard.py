#!/usr/bin/env python3
"""Memory-guarded subprocess runner for an Apple Silicon Mac (unified memory).

Hard rule for this machine: a MacBook Pro M1 Pro with 16 GiB of *unified*
memory, shared by the CPU, the GPU and the desktop, and the desktop must stay
responsive while a model runs. There is no separate VRAM to protect; what
freezes the Mac is memory the desktop cannot get back. Measured during this
work: runs that wired 12.8-13.8 GiB for Metal and re-read spilled layers from
the SSD (78-149 GB per request) drove `kern.memorystatus_level` to 2-6 % and
froze the desktop -- and the original 15 s critical-pressure kill never fired,
because pressure oscillated between warn and critical instead of holding.

So the limits act early, on five independent signals, and kill the process
group on the first breach. The stall probe (last) measures what a user feels;
the other four are backstops:

  * wired memory     -- system-wide `wire_count`. Metal residency wires every
                        GPU buffer (weights, KV cache, compute), and wired pages
                        can never be paged out to make room for the desktop.
                        Enforced against --wired-cap-mib (default 13312), so at
                        least 3 GiB of RAM always stays pageable. This is a
                        system-wide number and the desktop is the other tenant:
                        its own wired baseline drifted 1.9 -> 4.5 GiB within an
                        hour here (Apple Intelligence's on-device model). Read
                        the printed baseline before interpreting a peak.
  * free memory      -- `kern.memorystatus_level`, the "memory free percentage"
                        `memory_pressure` prints (free + file-backed pages).
                        Killed after it stays below --min-free-pct (default 5)
                        for --hold-s (default 5 s). Only a backstop: a run at
                        12.5 GiB wired and 7 % free measured stall probes of
                        11 ms median / 21 ms max -- no stall at all -- while the
                        freezes came with 78-149 GB of SSD re-reads. The stall
                        probe below is the primary responsiveness limit.
  * memory pressure  -- `kern.memorystatus_vm_pressure_level` (1 normal, 2 warn,
                        4 critical). Killed after --pressure-kill-s (default
                        2 s) of continuous critical pressure.
  * swap growth      -- swap in use minus the value sampled before launch,
                        against --swap-cap-mib (default 1024). Weight spill
                        through mmap never writes swap, so growth here is the
                        desktop being paged out to make room for the run.
  * desktop stalls   -- the direct measure of "the Mac froze". Once a second
                        the monitor execs /usr/bin/true and re-touches one 16
                        MiB slice of 128 MiB it otherwise leaves idle for ~8 s
                        (an app you switch back to), timing each. Idle
                        baseline: 4-14 ms for the slower of the two. Killed after two
                        consecutive probes slower than --max-stall-ms (default
                        1000), or one slower than 3x that.
                        `stall_p50_ms` / `stall_max_ms` record it.

Spilling *weights* to disk is acceptable in principle -- they are a read-only
mmap that macOS can drop and re-read -- but sustained spill saturates the SSD
that every other app pages in from, which is exactly what froze the desktop.
Treat a kill as "this configuration does not fit", not as noise.

Everything else is recorded, because the numbers answer different questions:

  * `footprint_peak_mib` -- phys_footprint of the guarded process tree: its
                         anonymous memory, compressed pages included (a CPU-side
                         KV cache, compute buffers). It does NOT include the
                         mmap'd weights, even where Metal maps and wires them --
                         read those from `gpu_mem_*` / `wired_*`.
  * `gpu_mem_peak_mib` -- IOAccelerator "In use system memory": all GPU-resident
                         memory on the machine, desktop included. Read the
                         baseline before interpreting it.
  * `wired_peak_mib`   -- system wired memory. Metal residency wires buffers,
                         so this tracks the GPU-resident share of the model.
  * `disk_read_mib`    -- bytes the guarded tree read from disk. With weights
                         spilled this is the per-run cost of re-reading them;
                         divide by tokens to get the per-token spill.
  * `mem_free_pct_min` -- minimum of `kern.memorystatus_level` (the "memory
                         free percentage" `memory_pressure` prints).
  * `cpu_busy_pct` / `bg_cpu_pct` -- host CPU busy %, with and without the
                         guarded tree. Arms measured against a busy desktop are
                         not comparable with arms measured against an idle one.
  * `low_power_mode` / `on_ac` -- Low Power Mode caps clocks; record it.

Stdlib only (ctypes into libSystem). Usable as a library (run_guarded) or as a
CLI:

    scripts/guard.py [--max-stall-ms 1000] [--wired-cap-mib 13312] \
        [--min-free-pct 5] [--pressure-kill-s 2] [--swap-cap-mib 1024] \
        [--timeout 600] [--out results/guard.jsonl] [--label NAME] -- <cmd> ...
"""

import argparse
import ctypes
import ctypes.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

DEFAULT_WIRED_CAP_MIB = 13312.0
DEFAULT_MIN_FREE_PCT = 5.0
DEFAULT_HOLD_S = 5.0
DEFAULT_PRESSURE_KILL_S = 2.0
DEFAULT_SWAP_CAP_MIB = 1024.0
DEFAULT_MAX_STALL_MS = 1000.0
PROBE_MIB = 128
PROBE_SLICES = 8
POLL_S = 0.05


class Limits:
    """The kill thresholds; 0 disables one. Defaults protect the desktop."""

    def __init__(self, wired_cap_mib=DEFAULT_WIRED_CAP_MIB,
                 min_free_pct=DEFAULT_MIN_FREE_PCT, hold_s=DEFAULT_HOLD_S,
                 pressure_kill_s=DEFAULT_PRESSURE_KILL_S,
                 swap_cap_mib=DEFAULT_SWAP_CAP_MIB,
                 max_stall_ms=DEFAULT_MAX_STALL_MS):
        self.wired_cap_mib = wired_cap_mib
        self.min_free_pct = min_free_pct
        self.hold_s = hold_s
        self.pressure_kill_s = pressure_kill_s
        self.swap_cap_mib = swap_cap_mib
        self.max_stall_ms = max_stall_ms

    def as_dict(self):
        return dict(self.__dict__)

    @staticmethod
    def add_args(ap):
        ap.add_argument("--wired-cap-mib", type=float, default=DEFAULT_WIRED_CAP_MIB,
                        help="kill if system wired memory exceeds this (0 = off)")
        ap.add_argument("--min-free-pct", type=float, default=DEFAULT_MIN_FREE_PCT,
                        help="kill if memory free %% stays below this for "
                             "--hold-s (0 = off)")
        ap.add_argument("--hold-s", type=float, default=DEFAULT_HOLD_S)
        ap.add_argument("--pressure-kill-s", type=float,
                        default=DEFAULT_PRESSURE_KILL_S,
                        help="kill after this long in critical pressure (0 = off)")
        ap.add_argument("--swap-cap-mib", type=float, default=DEFAULT_SWAP_CAP_MIB,
                        help="kill if swap use grows by more than this (0 = off)")
        ap.add_argument("--max-stall-ms", type=float, default=DEFAULT_MAX_STALL_MS,
                        help="kill after two consecutive desktop-stall probes "
                             "slower than this (0 = off)")

    @classmethod
    def from_args(cls, a):
        return cls(a.wired_cap_mib, a.min_free_pct, a.hold_s,
                   a.pressure_kill_s, a.swap_cap_mib, a.max_stall_ms)


PRESSURE_NORMAL, PRESSURE_WARN, PRESSURE_CRITICAL = 1, 2, 4

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_MIB = 1048576.0


# ------------------------------------------------------------------ sysctl

def _sysctl_raw(name, size):
    buf = ctypes.create_string_buffer(size)
    n = ctypes.c_size_t(size)
    if _libc.sysctlbyname(name.encode(), buf, ctypes.byref(n), None, 0) != 0:
        return None
    return buf.raw[:n.value]


def _sysctl_int(name):
    raw = _sysctl_raw(name, 8)
    if raw is None:
        return None
    return int.from_bytes(raw, "little", signed=True)


class _XswUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64),
                ("used", ctypes.c_uint64), ("pagesize", ctypes.c_uint32),
                ("encrypted", ctypes.c_uint32)]


def swap_used_mib():
    raw = _sysctl_raw("vm.swapusage", ctypes.sizeof(_XswUsage))
    if raw is None or len(raw) < ctypes.sizeof(_XswUsage):
        return None
    return _XswUsage.from_buffer_copy(raw).used / _MIB


def mem_free_pct():
    """`kern.memorystatus_level`: the 'System-wide memory free percentage'."""
    return _sysctl_int("kern.memorystatus_level")


def pressure_level():
    """1 normal, 2 warn, 4 critical."""
    return _sysctl_int("kern.memorystatus_vm_pressure_level")


PAGE = _sysctl_int("hw.pagesize") or 16384
NCPU = _sysctl_int("hw.ncpu") or os.cpu_count() or 1
MEMSIZE_MIB = (_sysctl_int("hw.memsize") or 0) / _MIB


# ------------------------------------------------------------- mach host

class _VmStats64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32), ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32), ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64), ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64), ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64), ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64), ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


_HOST_VM_INFO64 = 4
_HOST_CPU_LOAD_INFO = 3
_libc.mach_host_self.restype = ctypes.c_uint32
_HOST = _libc.mach_host_self()   # once: every call leaks a port right


def vm_stats():
    s = _VmStats64()
    count = ctypes.c_uint32(ctypes.sizeof(s) // 4)
    if _libc.host_statistics64(_HOST, _HOST_VM_INFO64, ctypes.byref(s),
                               ctypes.byref(count)) != 0:
        return None
    return s


def wired_mib():
    s = vm_stats()
    return None if s is None else s.wire_count * PAGE / _MIB


def _cpu_ticks():
    """Return (busy_ticks, total_ticks) summed over all CPUs, or None."""
    ticks = (ctypes.c_uint32 * 4)()
    count = ctypes.c_uint32(4)
    if _libc.host_statistics(_HOST, _HOST_CPU_LOAD_INFO, ticks,
                             ctypes.byref(count)) != 0:
        return None
    user, system, idle, nice = ticks
    return user + system + nice, user + system + idle + nice


_CLK_TCK = os.sysconf("SC_CLK_TCK")


# ---------------------------------------------------------------- libproc

class _RusageV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
        "pageins", "wired_size", "resident_size", "phys_footprint",
        "proc_start_abstime", "proc_exit_abstime", "child_user_time",
        "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups",
        "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten")]


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_tb = _Timebase()
_libc.mach_timebase_info(ctypes.byref(_tb))
# rusage times are mach ticks, not ns, on Apple Silicon (numer/denom = 125/3).
_TICK_NS = _tb.numer / float(_tb.denom or 1)

_PROC_PPID_ONLY = 6


def _rusage(pid):
    ru = _RusageV2()
    if _libc.proc_pid_rusage(pid, 2, ctypes.byref(ru)) != 0:
        return None
    return ru


def _children(pid):
    buf = (ctypes.c_int * 512)()
    n = _libc.proc_listpids(_PROC_PPID_ONLY, pid, buf, ctypes.sizeof(buf))
    return [buf[i] for i in range(max(0, n) // 4) if buf[i] > 0]


def _proc_tree(root_pid):
    """Return {pid: rusage} for root_pid and all its descendants."""
    out = {}
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in out:
            continue
        ru = _rusage(pid)
        if ru is None:
            continue
        out[pid] = ru
        stack.extend(_children(pid))
    return out


# -------------------------------------------------------------------- GPU

_IOREG_RE = re.compile(r'"(In use system memory|Alloc system memory|'
                       r'Device Utilization %)"=(\d+)')


def gpu_stats():
    """IOAccelerator PerformanceStatistics: (in_use_mib, alloc_mib, util_pct).

    ~25 ms per call (it spawns ioreg), so the monitor reads it at 2 Hz.
    """
    try:
        txt = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c",
                              "IOAccelerator"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    vals = dict((k, int(v)) for k, v in _IOREG_RE.findall(txt))
    if "In use system memory" not in vals:
        return None
    return (vals["In use system memory"] / _MIB,
            vals.get("Alloc system memory", 0) / _MIB,
            vals.get("Device Utilization %"))


def gpu_mem_mib():
    g = gpu_stats()
    return None if g is None else g[0]


def power_state():
    """(low_power_mode, on_ac) from pmset; either may be None."""
    lpm = ac = None
    try:
        txt = subprocess.run(["pmset", "-g"], capture_output=True, text=True,
                             timeout=5).stdout
        m = re.search(r"^\s*lowpowermode\s+(\d)", txt, re.M)
        lpm = None if m is None else m.group(1) == "1"
        txt = subprocess.run(["pmset", "-g", "batt"], capture_output=True,
                             text=True, timeout=5).stdout
        ac = "AC Power" in txt
    except (OSError, subprocess.SubprocessError):
        pass
    return lpm, ac


def snapshot():
    """One-shot system memory reading, for printing a baseline."""
    g = gpu_stats()
    return {
        "mem_free_pct": mem_free_pct(),
        "pressure": pressure_level(),
        "swap_used_mib": _r(swap_used_mib()),
        "wired_mib": _r(wired_mib()),
        "gpu_mem_mib": None if g is None else _r(g[0]),
    }


def _r(v, nd=1):
    return None if v is None else round(v, nd)


# ----------------------------------------------------------------- settle

def settle(timeout=60.0, quiet_s=6.0, poll_s=2.0, slack_mib=64.0):
    """Block until the previous run's memory has been handed back.

    A just-exited model takes seconds to release its Metal buffers and for the
    compressor to settle; sampling a baseline inside that window makes the next
    arm's swap/GPU deltas meaningless. Waits for GPU memory to stop falling and
    for memory pressure to be back to normal, then returns the snapshot.
    """
    t0 = time.time()
    prev = None
    stable_since = None
    while time.time() - t0 < timeout:
        g = gpu_mem_mib()
        p = pressure_level()
        ok = (p is None or p == PRESSURE_NORMAL) and g is not None
        if ok and prev is not None and abs(g - prev) <= slack_mib:
            if stable_since is None:
                stable_since = time.time()
            if time.time() - stable_since >= quiet_s:
                break
        else:
            stable_since = None
        prev = g
        time.sleep(poll_s)
    else:
        print("warning: memory did not settle within %.0fs (pressure %s)"
              % (timeout, pressure_level()))
    return snapshot()


# ------------------------------------------------------------ stall probe

class StallProbe:
    """Times what a user would feel: launching a process, and touching memory
    that has sat idle (and that macOS may have compressed or swapped out)."""

    def __init__(self, mib=PROBE_MIB, slices=PROBE_SLICES):
        self.buf = bytearray(mib << 20)
        for i in range(0, len(self.buf), PAGE):
            self.buf[i] = 1
        # Touch one slice per sample, so each page sits idle for `slices`
        # seconds between touches -- long enough for macOS to compress or swap
        # it under pressure, like an app in the background.
        self.slice = len(self.buf) // slices
        self.next = 0
        self.samples = []

    def sample(self):
        t0 = time.perf_counter()
        try:
            subprocess.run(["/usr/bin/true"], timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass
        t1 = time.perf_counter()
        b = self.buf
        lo = self.next * self.slice
        for i in range(lo, lo + self.slice, PAGE):
            b[i] ^= 1
        self.next = (self.next + 1) % (len(b) // self.slice)
        t2 = time.perf_counter()
        ms = 1000.0 * max(t1 - t0, t2 - t1)
        self.samples.append(ms)
        return ms

    def stats(self):
        if not self.samples:
            return None, None
        xs = sorted(self.samples)
        return xs[len(xs) // 2], xs[-1]


# ---------------------------------------------------------------- monitor

class Monitor(threading.Thread):
    """Polls system memory and the child tree; kills on the first limit breach."""

    # Ticks between the expensive reads (ioreg spawn, process-tree walk). The
    # cheap sysctls that enforce the limits stay on every tick.
    PROC_EVERY = 10
    PROBE_EVERY = 20

    def __init__(self, pid, limits=None, poll_s=POLL_S):
        super().__init__(daemon=True)
        self.pid = pid
        self.limits = limits or Limits()
        self.poll_s = poll_s
        self.stop_flag = threading.Event()

        self.swap_base = swap_used_mib()
        self.swap_peak = self.swap_base or 0.0
        self.wired_base = wired_mib()
        self.wired_peak = self.wired_base or 0.0
        self.free_base = mem_free_pct()
        self.free_min = self.free_base
        self.pressure_max = pressure_level() or 0
        self.critical_s = 0.0
        self._critical_since = None
        self._low_free_since = None
        self.probe = StallProbe()
        self._slow_probes = 0
        g = gpu_stats()
        self.gpu_base = None if g is None else g[0]
        self.gpu_peak = self.gpu_base or 0.0
        self._gpu_util = []
        vs = vm_stats()
        self._pageins0 = None if vs is None else vs.pageins
        self._pageins1 = self._pageins0

        self.footprint_peak = 0.0
        self.rss_peak = 0.0
        self._io = {}       # pid -> (first bytesread, last bytesread)
        self._cpu = {}      # pid -> (first cpu ns, last cpu ns)
        self._cpu_prev = None
        self._cpu_busy = 0
        self._cpu_total = 0
        self._t0 = time.time()
        self._t1 = self._t0

        self.violation = False
        self.violation_reason = None
        self.samples = 0

    def _kill(self, reason):
        if self.violation:
            return
        self.violation = True
        self.violation_reason = reason
        try:
            os.killpg(os.getpgid(self.pid), signal.SIGKILL)
        except OSError:
            pass

    def run(self):
        tick = 0
        while not self.stop_flag.is_set():
            now = time.time()
            cur = _cpu_ticks()
            if cur is not None:
                if self._cpu_prev is not None:
                    self._cpu_busy += cur[0] - self._cpu_prev[0]
                    self._cpu_total += cur[1] - self._cpu_prev[1]
                self._cpu_prev = cur

            lim = self.limits
            vs = vm_stats()
            if vs is not None:
                wired = vs.wire_count * PAGE / _MIB
                self.wired_peak = max(self.wired_peak, wired)
                self._pageins1 = vs.pageins
                if lim.wired_cap_mib and wired > lim.wired_cap_mib:
                    self._kill("wired memory %.0f MiB > cap %.0f"
                               % (wired, lim.wired_cap_mib))
            sw = swap_used_mib()
            if sw is not None:
                self.swap_peak = max(self.swap_peak, sw)
                if (lim.swap_cap_mib and self.swap_base is not None
                        and sw - self.swap_base > lim.swap_cap_mib):
                    self._kill("swap grew %.0f MiB (cap %.0f)"
                               % (sw - self.swap_base, lim.swap_cap_mib))
            p = pressure_level()
            if p is not None:
                self.pressure_max = max(self.pressure_max, p)
                if p >= PRESSURE_CRITICAL:
                    if self._critical_since is None:
                        self._critical_since = now
                    held = now - self._critical_since
                    if lim.pressure_kill_s and held >= lim.pressure_kill_s:
                        self._kill("critical memory pressure for %.1f s" % held)
                elif self._critical_since is not None:
                    self.critical_s += now - self._critical_since
                    self._critical_since = None
            fp = mem_free_pct()
            if fp is not None:
                self.free_min = fp if self.free_min is None else min(self.free_min, fp)
                if lim.min_free_pct and fp < lim.min_free_pct:
                    if self._low_free_since is None:
                        self._low_free_since = now
                    if now - self._low_free_since >= lim.hold_s:
                        self._kill("memory free %d%% < %.0f%% for %.1f s"
                                   % (fp, lim.min_free_pct,
                                      now - self._low_free_since))
                else:
                    self._low_free_since = None
            self.samples += 1

            if tick % self.PROBE_EVERY == 0:
                ms = self.probe.sample()
                if lim.max_stall_ms and ms > lim.max_stall_ms:
                    self._slow_probes += 1
                    if self._slow_probes >= 2 or ms > 3 * lim.max_stall_ms:
                        self._kill("desktop stalled %.0f ms (limit %.0f)"
                                   % (ms, lim.max_stall_ms))
                else:
                    self._slow_probes = 0

            if tick % self.PROC_EVERY == 0:
                g = gpu_stats()
                if g is not None:
                    self.gpu_peak = max(self.gpu_peak, g[0])
                    if g[2] is not None:
                        self._gpu_util.append(g[2])
                tree = _proc_tree(self.pid)
                fsum = sum(ru.phys_footprint for ru in tree.values()) / _MIB
                rsum = sum(ru.resident_size for ru in tree.values()) / _MIB
                self.footprint_peak = max(self.footprint_peak, fsum)
                self.rss_peak = max(self.rss_peak, rsum)
                for pid, ru in tree.items():
                    io0 = self._io.get(pid, (ru.diskio_bytesread,))[0]
                    self._io[pid] = (io0, ru.diskio_bytesread)
                    ns = (ru.user_time + ru.system_time) * _TICK_NS
                    c0 = self._cpu.get(pid, (ns,))[0]
                    self._cpu[pid] = (c0, ns)
                self._t1 = now
            tick += 1
            self.stop_flag.wait(self.poll_s)
        if self._critical_since is not None:
            self.critical_s += time.time() - self._critical_since

    @property
    def disk_read_mib(self):
        # The root pid execs straight into the workload, so its counter starts
        # at ~0 and its whole value is the run's own reading.
        return sum(b1 for _, b1 in self._io.values()) / _MIB

    @property
    def cpu_busy_pct(self):
        """Mean CPU busy % across all cores during the run (workload included)."""
        if not self._cpu_total:
            return None
        return 100.0 * self._cpu_busy / self._cpu_total

    @property
    def bg_cpu_pct(self):
        """Mean CPU busy % across all cores, EXCLUDING the guarded process tree.

        This is the contention the measurement had to fight for; it is the
        number to quote when judging whether two arms are comparable.
        """
        if not self._cpu_total or not self._cpu:
            return None
        busy_s = self._cpu_busy / float(_CLK_TCK)
        total_s = self._cpu_total / float(_CLK_TCK)
        child_s = sum(c1 - c0 for c0, c1 in self._cpu.values()) / 1e9
        return 100.0 * max(0.0, busy_s - child_s) / total_s

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=5.0)

    def result(self):
        lpm, ac = power_state()
        return {
            "violation": self.violation,
            "violation_reason": self.violation_reason,
            "limits": self.limits.as_dict(),
            "swap_baseline_mib": _r(self.swap_base),
            "swap_peak_mib": _r(self.swap_peak),
            "swap_delta_mib": None if self.swap_base is None
            else _r(self.swap_peak - self.swap_base),
            "pressure_max": self.pressure_max,
            "pressure_critical_s": _r(self.critical_s),
            "mem_free_pct_baseline": self.free_base,
            "mem_free_pct_min": self.free_min,
            "wired_baseline_mib": _r(self.wired_base),
            "wired_peak_mib": _r(self.wired_peak),
            "gpu_mem_baseline_mib": _r(self.gpu_base),
            "gpu_mem_peak_mib": _r(self.gpu_peak),
            "gpu_util_mean_pct": _r(sum(self._gpu_util) / len(self._gpu_util))
            if self._gpu_util else None,
            "footprint_peak_mib": _r(self.footprint_peak),
            "rss_peak_mib": _r(self.rss_peak),
            "disk_read_mib": _r(self.disk_read_mib),
            "sys_pageins_mib": None if self._pageins0 is None
            else _r((self._pageins1 - self._pageins0) * PAGE / _MIB),
            "stall_p50_ms": _r(self.probe.stats()[0]),
            "stall_max_ms": _r(self.probe.stats()[1]),
            "cpu_busy_pct": _r(self.cpu_busy_pct),
            "bg_cpu_pct": _r(self.bg_cpu_pct),
            "low_power_mode": lpm,
            "on_ac": ac,
        }


def run_guarded(cmd, limits=None, timeout=None, log_path=None, cwd=None,
                env=None, stdin_text=None, quiet=False):
    """Run cmd under the memory limits. Returns a result dict (JSON-serializable)."""
    t0 = time.time()
    out_f = open(log_path, "wb") if log_path else None
    try:
        p = subprocess.Popen(
            cmd,
            stdout=out_f or subprocess.PIPE,
            stderr=subprocess.STDOUT if out_f else subprocess.PIPE,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
    except OSError as e:
        if out_f:
            out_f.close()
        return {"cmd": cmd, "error": str(e), "exit_code": None, "wall_s": 0.0}

    mon = Monitor(p.pid, limits)
    mon.start()

    # The child runs in its own session, so a Ctrl-C / SIGTERM aimed at us never
    # reaches it. Forward the signal to the child's process group instead, or an
    # interrupted serve.sh would leave llama-server holding ~10 GiB of wired
    # Metal memory with nobody to stop it.
    def _forward(signum, _frame):
        try:
            os.killpg(os.getpgid(p.pid), signum)
        except OSError:
            pass

    prev_handlers = {}
    for _sig in (signal.SIGINT, signal.SIGTERM):
        try:
            prev_handlers[_sig] = signal.signal(_sig, _forward)
        except (ValueError, OSError):
            pass

    stdout = b""
    timed_out = False
    try:
        if stdin_text is not None:
            try:
                p.stdin.write(stdin_text.encode())
                p.stdin.close()
            except OSError:
                pass
        if timeout:
            try:
                stdout, _ = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except OSError:
                    pass
                stdout, _ = p.communicate()
        else:
            stdout, _ = p.communicate()
    finally:
        for _sig, _prev in prev_handlers.items():
            try:
                signal.signal(_sig, _prev)
            except (ValueError, OSError):
                pass
        mon.finish()
        if out_f:
            out_f.close()

    wall = time.time() - t0
    text = stdout.decode("utf-8", "replace") if stdout else ""
    if out_f and log_path:
        try:
            with open(log_path, "r", errors="replace") as f:
                text = f.read()
        except OSError:
            pass
    if not quiet and text and not out_f:
        sys.stdout.write(text)

    res = {
        "cmd": cmd,
        "exit_code": p.returncode,
        "wall_s": round(wall, 3),
        "timed_out": timed_out,
        "log": log_path,
        "stdout": text if out_f is None else None,
    }
    res.update(mon.result())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    Limits.add_args(ap)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None, help="append result JSON to this file")
    ap.add_argument("--label", default=None)
    ap.add_argument("--cwd", default=None)
    ap.add_argument("--snapshot", action="store_true",
                    help="print one system memory reading and exit")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)

    if args.snapshot:
        print(json.dumps(snapshot()))
        return 0

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("no command given")

    res = run_guarded(cmd, limits=Limits.from_args(args), timeout=args.timeout,
                      log_path=args.log, cwd=args.cwd)
    res["label"] = args.label
    res["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(res) + "\n")
    sys.stderr.write(json.dumps(res, indent=2) + "\n")
    return 0 if res.get("exit_code") == 0 and not res.get("violation") else 1


if __name__ == "__main__":
    sys.exit(main())
