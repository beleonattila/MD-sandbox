"""Resource requests, the machine's capacity, and launching a job inside its share.

A request says how much of the laptop a job may use::

    --cpus 4c8t --gpu 100 --mem-leave 8G        # 4 P-cores (8 threads), whole GPU,
                                                # memory capped so 8 GB stay free for you
    --preset full                               # everything (see PRESETS)

How each limit is enforced (all without root, measured 2026-11-28 on this laptop):

- **CPU**: the job is pinned to its threads (``sched_setaffinity``), so it cannot touch the
  others. Concurrent jobs get disjoint threads.
- **Memory**: the job runs in a user systemd scope with ``MemoryMax`` and no swap. Over the
  cap, the kernel kills that job alone (exit 137), never your browser.
- **GPU share**: below 100 %, the job is an NVIDIA MPS client with
  ``CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`` (50 % gave 55 % of full speed, 25 % gave 23 %)
  and ``CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`` (a hard VRAM cap). At 100 % no MPS is used.
  ``--gpu 0`` hides the GPU (``CUDA_VISIBLE_DEVICES=""``).
- **Priority**: ``nice`` (default 10), so your foreground work wins any contention.

CPU spec grammar (``--cpus``)::

    all        every hardware thread
    8 / 8t     8 threads, E-core threads first (gentlest on the desktop)
    4c         4 cores with all their threads, P-cores first
    4c8t       4 cores, 8 threads (= 4 hyper-threaded P-cores); 4c4t = one thread per core
    6e / 2p    6 E-cores / 2 P-cores (all their threads)
    0-7,12     exactly these threads
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

GIB = 1024**3
VRAM_BUDGET_GB = 5.0  # CLAUDE.md: anything needing more than ~5 GB does not run here
SYSTEM_RESERVE_GB = 1.0  # never hand out the last GB, whatever the request says


# ----------------------------------------------------------------------------- topology


@dataclass(frozen=True)
class Core:
    """One physical core: its hardware threads and whether it is a performance core."""

    id: int
    threads: tuple[int, ...]
    perf: bool


@lru_cache(maxsize=1)
def cpu_topology(sysfs: str = "/sys/devices/system/cpu") -> tuple[Core, ...]:
    """Physical cores of this machine. P-cores are those with hyper-threading siblings.

    On the i7-13650HX: 6 P-cores (threads 0-11, two each) and 8 E-cores (threads 12-19).
    A machine without hybrid cores reports every core as ``perf``.
    """
    groups: dict[tuple[int, ...], None] = {}
    base = Path(sysfs)
    for d in sorted(base.glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        sib = d / "topology" / "thread_siblings_list"
        try:
            ids = tuple(parse_cpu_list(sib.read_text().strip()))
        except OSError:
            continue
        groups.setdefault(ids, None)
    if not groups:
        n = os.cpu_count() or 1
        return tuple(Core(i, (i,), True) for i in range(n))
    hybrid = len({len(g) for g in groups}) > 1
    return tuple(Core(i, g, (len(g) > 1) if hybrid else True) for i, g in enumerate(sorted(groups)))


def parse_cpu_list(text: str) -> list[int]:
    """``"0-3,8"`` -> ``[0, 1, 2, 3, 8]``."""
    out: list[int] = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def format_cpu_list(cpus: Iterable[int]) -> str:
    """``[0, 1, 2, 3, 8]`` -> ``"0-3,8"``."""
    xs = sorted(set(cpus))
    parts: list[str] = []
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        parts.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(parts)


_SPEC = re.compile(r"^(?:(?P<n>\d+)(?P<k>[cpe])(?:(?P<t>\d+)t)?|(?P<nt>\d+)t?)$")


def validate_cpu_spec(spec: str, topo: tuple[Core, ...] | None = None) -> None:
    """Raise ``ValueError`` if ``spec`` can never be satisfied on this machine."""
    topo = topo or cpu_topology()
    if pick_cpus(spec, set(), topo) is None:
        n_thr = sum(len(c.threads) for c in topo)
        n_p = sum(c.perf for c in topo)
        raise ValueError(
            f"--cpus {spec!r} does not fit this machine ({len(topo)} cores: {n_p} P-cores "
            f"with 2 threads, {len(topo) - n_p} E-cores; {n_thr} threads)"
        )


def pick_cpus(spec: str, busy: set[int], topo: tuple[Core, ...] | None = None) -> list[int] | None:
    """Threads for ``spec`` among those not in ``busy``, or ``None`` if they are not free."""
    topo = topo or cpu_topology()
    spec = str(spec).strip().lower()
    free_core = [c for c in topo if not (set(c.threads) & busy)]
    if spec == "all":
        every = [t for c in topo for t in c.threads]
        return None if busy & set(every) else every
    if re.match(r"^[\d,\-]+$", spec) and ("," in spec or "-" in spec):
        want = parse_cpu_list(spec)
        known = {t for c in topo for t in c.threads}
        if not set(want) <= known or set(want) & busy:
            return None
        return want
    m = _SPEC.match(spec)
    if not m:
        raise ValueError(f"cannot parse --cpus {spec!r} (try 4c8t, 8t, 6e, 2p, all, 0-7)")
    if m.group("nt"):  # N threads: E-core threads first, then P-core threads
        n = int(m.group("nt"))
        pool = [t for c in sorted(topo, key=lambda c: c.perf) for t in c.threads]
        pool = [t for t in pool if t not in busy]
        return pool[:n] if len(pool) >= n else None
    n, kind = int(m.group("n")), m.group("k")
    threads = int(m.group("t")) if m.group("t") else None
    if kind == "c":
        if threads is None:
            cores = sorted(free_core, key=lambda c: not c.perf)
            return _take_cores(cores, n, per_core=None)
        if threads == n:
            cores = sorted(free_core, key=lambda c: not c.perf)
            return _take_cores(cores, n, per_core=1)
        if threads % n:
            raise ValueError(f"--cpus {spec!r}: threads must be a multiple of cores")
        per = threads // n
        cores = [c for c in free_core if len(c.threads) >= per]
        cores.sort(key=lambda c: not c.perf)
        return _take_cores(cores, n, per_core=per)
    cores = [c for c in free_core if c.perf == (kind == "p")]
    return _take_cores(cores, n, per_core=threads // n if threads else None)


def _take_cores(cores: list[Core], n: int, per_core: int | None) -> list[int] | None:
    if len(cores) < n:
        return None
    out: list[int] = []
    for c in cores[:n]:
        out.extend(c.threads if per_core is None else c.threads[:per_core])
    return out


# ------------------------------------------------------------------------------ machine


def mem_total_bytes(meminfo: str = "/proc/meminfo") -> int:
    """Physical memory (``MemTotal``)."""
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemTotal not found")


def parse_size_gb(text: str | float | int) -> float:
    """``"8G"``, ``"512M"``, ``8`` -> gigabytes (GiB)."""
    if isinstance(text, int | float):
        return float(text)
    s = str(text).strip().upper().rstrip("B").rstrip("I")
    mult = {"G": 1.0, "M": 1 / 1024, "T": 1024.0}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


def on_ac_power(sysfs: str = "/sys/class/power_supply") -> bool | None:
    """True on mains, False on battery, None if the machine reports no mains supply."""
    seen = False
    for d in Path(sysfs).glob("*"):
        try:
            kind = (d / "type").read_text().strip()
        except OSError:
            continue
        if kind == "Mains":
            seen = True
            try:
                if (d / "online").read_text().strip() == "1":
                    return True
            except OSError:
                pass
    return False if seen else None


def gpu_free_vram_gb() -> float | None:
    """Free VRAM on GPU 0 from ``nvidia-smi``, or None if it cannot be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        return float(out.split()[0]) / 1024.0
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


@lru_cache(maxsize=1)
def systemd_scope_available() -> bool:
    """True when ``systemd-run --user --scope`` works (it does in a desktop session)."""
    if shutil.which("systemd-run") is None:
        return False
    try:
        res = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "--collect", "true"],
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


# ------------------------------------------------------------------------------ request


@dataclass
class Request:
    """What a job asks for. Sizes in GiB; ``None`` time limit = run to the end."""

    cpus: str = "8t"
    gpu: int = 100  # percent of the GPU's compute units; 0 hides the GPU
    vram_gb: float | None = None  # default: 5 GB x gpu share, at least 1 GB
    mem_gb: float | None = None  # hard cap; or
    mem_leave_gb: float | None = 4.0  # cap = total - leave - other jobs' caps
    nice: int = 10
    on_battery: str = "pause"  # pause | run
    time_limit_min: float | None = None
    min_slice_min: float = 60.0
    grace_min: float = 0.0  # ABFE: may overrun to reach a checkpoint

    def vram(self) -> float:
        if self.gpu <= 0:
            return 0.0
        if self.vram_gb is not None:
            return float(self.vram_gb)
        return max(1.0, VRAM_BUDGET_GB * self.gpu / 100.0)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Request:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in json.loads(text).items() if k in names})

    def validate(self) -> None:
        validate_cpu_spec(self.cpus)
        if not 0 <= int(self.gpu) <= 100:
            raise ValueError("--gpu is a percentage, 0-100")
        if self.vram() > VRAM_BUDGET_GB + 1e-9:
            raise ValueError(f"--vram over the {VRAM_BUDGET_GB:g} GB budget of this GPU")
        if self.on_battery not in ("pause", "run"):
            raise ValueError("--on-battery is pause or run")
        if self.time_limit_min is not None and self.time_limit_min <= 0:
            raise ValueError("--time must be positive (or 'none')")
        total = mem_total_bytes() / GIB
        if self.mem_gb is not None and self.mem_gb > total - SYSTEM_RESERVE_GB:
            raise ValueError(f"--mem {self.mem_gb:g}G leaves less than 1 GB of {total:.1f} GB")
        if self.mem_leave_gb is not None and self.mem_leave_gb > total - 1.0:
            raise ValueError(f"--mem-leave {self.mem_leave_gb:g}G is more than this machine has")

    def describe(self) -> str:
        mem = (
            f"mem cap {self.mem_gb:g} GB"
            if self.mem_gb is not None
            else f"leave {self.mem_leave_gb:g} GB free"
        )
        gpu = "no GPU" if self.gpu <= 0 else f"GPU {self.gpu}% (VRAM cap {self.vram():g} GB)"
        lim = "no time limit" if self.time_limit_min is None else f"{self.time_limit_min:g} min"
        return f"cpus {self.cpus} · {gpu} · {mem} · nice {self.nice} · {lim}"


PRESETS: dict[str, dict[str, Any]] = {
    # Everything, for when you are not using the laptop.
    "full": {"cpus": "all", "gpu": 100, "mem_leave_gb": 2.0, "nice": 0, "vram_gb": 5.0},
    # Background while you browse: the 8 E-cores, half the GPU, 8 GB left for you.
    "background": {"cpus": "8e", "gpu": 50, "mem_leave_gb": 8.0, "nice": 19},
}


def build_request(preset: str | None = None, **overrides: Any) -> Request:
    """A request from a preset plus explicit overrides (``None`` values are ignored)."""
    base: dict[str, Any] = {}
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; known: {', '.join(PRESETS)}")
        base.update(PRESETS[preset])
    over = {k: v for k, v in overrides.items() if v is not None}
    if "mem_gb" in over:
        base.pop("mem_leave_gb", None)
        over.setdefault("mem_leave_gb", None)
    if "mem_leave_gb" in over:
        base.pop("mem_gb", None)
    base.update(over)
    req = Request(**base)
    if req.mem_gb is not None:
        req.mem_leave_gb = None
    return req


# --------------------------------------------------------------------------- allocation


@dataclass
class Allocation:
    """Concrete resources given to one session of a job."""

    cpus: list[int]
    gpu: int
    vram_gb: float
    mem_gb: float
    nice: int
    mps: bool = False
    leave_gb: float = 0.0  # memory this job promised to keep free for you
    scope: bool = False
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "cpus": format_cpu_list(self.cpus),
            "n_threads": len(self.cpus),
            "gpu_pct": self.gpu,
            "vram_gb": round(self.vram_gb, 2),
            "mem_gb": round(self.mem_gb, 2),
            "nice": self.nice,
            "mps": self.mps,
            "leave_gb": round(self.leave_gb, 2),
        }


def allocate(
    req: Request,
    running: Iterable[Allocation],
    mem_total_gb: float | None = None,
    topo: tuple[Core, ...] | None = None,
    free_vram_gb: float | None = None,
) -> tuple[Allocation | None, str]:
    """Fit ``req`` beside the ``running`` allocations; returns (allocation, reason if not)."""
    running = list(running)
    total = mem_total_gb if mem_total_gb is not None else mem_total_bytes() / GIB
    busy = {t for a in running for t in a.cpus}
    cpus = pick_cpus(req.cpus, busy, topo)
    if cpus is None:
        return None, f"CPU threads for {req.cpus!r} are busy"
    gpu_used = sum(a.gpu for a in running)
    vram_used = sum(a.vram_gb for a in running)
    if req.gpu > 0:
        if gpu_used + req.gpu > 100:
            return None, f"GPU share busy ({gpu_used}% in use, {req.gpu}% asked)"
        if vram_used + req.vram() > VRAM_BUDGET_GB + 1e-9:
            return None, f"VRAM budget busy ({vram_used:g} of {VRAM_BUDGET_GB:g} GB given out)"
        if free_vram_gb is not None and free_vram_gb + 1e-9 < req.vram() and not running:
            return None, f"only {free_vram_gb:.1f} GB VRAM free (another program uses the GPU?)"
    # Memory: every running job's "leave N GB for me" stays a promise while it runs, so the
    # jobs together never take more than total minus the largest leave (and the last 1 GB).
    mem_used = sum(a.mem_gb for a in running)
    leave = max([SYSTEM_RESERVE_GB, float(req.mem_leave_gb or 0.0)] + [a.leave_gb for a in running])
    ceiling = total - leave
    mem = float(req.mem_gb) if req.mem_gb is not None else ceiling - mem_used
    floor = 0.05 if req.mem_gb is not None else 0.5  # a leftover under 0.5 GB is useless
    if mem < floor or mem_used + mem > ceiling + 1e-9:
        return None, (
            f"memory busy ({mem_used:.1f} GB given to running jobs, {leave:g} GB kept free "
            f"for you, of {total:.1f} GB)"
        )
    alloc = Allocation(
        cpus=cpus,
        gpu=int(req.gpu),
        vram_gb=req.vram(),
        mem_gb=mem,
        nice=int(req.nice),
        mps=0 < req.gpu < 100,
        leave_gb=float(req.mem_leave_gb or 0.0),
    )
    return alloc, ""


def child_env(alloc: Allocation, base: Mapping[str, str], mps_dir: Path | None) -> dict[str, str]:
    """Environment for a job's process: thread counts, GPU visibility, MPS limits."""
    env = dict(base)
    n = str(len(alloc.cpus))
    for k in (
        "OPENMM_CPU_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
    ):
        env[k] = n
    for k in (
        "CUDA_MPS_PIPE_DIRECTORY",
        "CUDA_MPS_LOG_DIRECTORY",
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
        "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT",
    ):
        env.pop(k, None)
    if alloc.gpu <= 0:
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif alloc.mps:
        if mps_dir is None:
            raise RuntimeError("a GPU share below 100% needs the MPS daemon")
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(mps_dir / "pipe")
        env["CUDA_MPS_LOG_DIRECTORY"] = str(mps_dir / "log")
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(alloc.gpu)
        env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = f"0={int(alloc.vram_gb * 1024)}M"
    env["MDBENCH_ALLOC"] = json.dumps(alloc.summary())
    return env


def launch_prefix(alloc: Allocation, unit: str, use_scope: bool) -> list[str]:
    """``systemd-run`` prefix that puts the job in its own memory-capped scope."""
    if not use_scope:
        return []
    mem = int(alloc.mem_gb * GIB)
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        f"--unit={unit}",
        "-p",
        f"MemoryMax={mem}",
        "-p",
        "MemorySwapMax=0",
        "--",
    ]


def preexec(alloc: Allocation) -> Callable[[], None]:
    """Pin to the job's threads and lower its priority, in the child before exec."""
    cpus, nice = list(alloc.cpus), int(alloc.nice)

    def _fn() -> None:
        os.sched_setaffinity(0, cpus)
        # absolute niceness (os.nice is relative to the scheduler's own); never below current
        cur = os.getpriority(os.PRIO_PROCESS, 0)
        os.setpriority(os.PRIO_PROCESS, 0, max(cur, nice))

    return _fn


__all__ = [
    "PRESETS",
    "Allocation",
    "Core",
    "Request",
    "allocate",
    "build_request",
    "child_env",
    "cpu_topology",
    "format_cpu_list",
    "launch_prefix",
    "on_ac_power",
    "parse_cpu_list",
    "parse_size_gb",
    "pick_cpus",
    "preexec",
]
