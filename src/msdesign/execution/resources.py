"""Local budget arithmetic. No reservation, scheduling or native permission."""
from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, isfinite
import os
from typing import NamedTuple


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected nonnegative integer resources")
    return value


@dataclass(frozen=True)
class Resources:
    """CPU slots, resident bytes and committed bytes. None means unmeasured."""
    cores: int | None
    memory_bytes: int | None
    commit_bytes: int | None

    def __post_init__(self):
        for value in (self.cores, self.memory_bytes, self.commit_bytes):
            if value is not None:
                _count(value)


def _commit_free():
    if os.name != "nt":
        return None
    import ctypes as c
    from ctypes.wintypes import DWORD

    class PerformanceInfo(c.Structure):
        _fields_ = ([("size", DWORD)] + [(name, c.c_size_t) for name in (
            "committed", "limit", "peak", "total", "available", "cache", "kernel",
            "paged", "nonpaged", "page_size")] + [("counts", DWORD * 3)])

    info = PerformanceInfo()
    if c.windll.psapi.GetPerformanceInfo(c.byref(info), c.sizeof(info)):
        return max(0, info.limit - info.committed) * info.page_size


def local_budget(*, dedicated=False, reserve_bytes=None):
    """Current headroom before study commitments. Keep at least 4 GiB or 20% by default."""
    import psutil
    if type(dedicated) is not bool:
        raise ValueError("Specify dedicated use explicitly")
    physical = psutil.cpu_count(logical=False)
    try:
        allowed = len(psutil.Process().cpu_affinity())
    except (AttributeError, psutil.Error):
        allowed = None
    cores = min(physical, allowed) if physical and allowed else None
    if cores and not dedicated:
        cores = max(1, cores * 3 // 4)
    ram = psutil.virtual_memory()
    margin = max(4 << 30, (ram.total + 4) // 5) if reserve_bytes is None else _count(reserve_bytes)
    commit = _commit_free()
    return Resources(cores, max(0, ram.available - margin),
                     None if commit is None else max(0, commit - margin))


class Capacity(NamedTuple):
    additional: int
    limiting: tuple[str, ...]


def additional_bytes(volumes, count=1):
    """A study's unassigned bytes can only cover growth on their own volume."""
    return sum(max(0, count*v["peak"]-v.get("included", 0)) for v in volumes)


def capacity(ready, *, available: Resources, each: Resources, active=Resources(0, 0, 0),
             pending=Resources(0, 0, 0), budget=None, volumes=(), verified=1, running=0):
    """Upper bound for additional identical jobs. Include internal threads in each.cores.

    Active memory already reduced system availability. Pending growth has not.
    Pass space_preview for one additional job with existing reservations included.
    verified limits total concurrent work, including the first useful job.
    """
    limits = {"ready": _count(ready), "verified": max(0, _count(verified) - _count(running))}
    if running and active.cores is not None and active.cores < running:
        raise ValueError("Include all running jobs in active cores")
    for field in ("cores", "memory_bytes", "commit_bytes"):
        free, cost, used, owed = (getattr(r, field) for r in (available, each, active, pending))
        cap = getattr(budget, field) if budget else None
        if None in (free, used, owed, cost) or not cost:
            limits[field + "_unknown"] = 0
            continue
        left = free - owed - (used if field == "cores" else 0)
        if cap is not None:
            left = min(left, cap - used - owed)
        limits[field] = max(0, left) // cost
    volumes = tuple(volumes)
    budget_left = None
    for v in volumes:
        peak = _count(v["peak"])
        left = _count(v["free"]) - _count(v["reserved"]) - _count(v["keep_free"])
        if v.get("exclusive") or v.get("pressure") or v.get("shortfall"):
            limits["disk"] = 0
        elif peak or left < 0:
            limits["disk"] = min(limits.get("disk", ready), max(0, left) // max(1, peak))
        if v.get("budget_left") is not None:
            budget_left = v["budget_left"] if budget_left is None else min(budget_left, v["budget_left"])
    if budget_left is not None:
        # Beyond the existing ceiling only a tie matters. Each volume exhausts its share separately.
        counts = range(min(limits.values())+2)
        fit = bisect_right(counts, budget_left, key=lambda n: additional_bytes(volumes, n))
        limits["disk_budget"] = max(0, fit-1)
    n = min(limits.values())
    return Capacity(n, tuple(k for k, value in limits.items() if value == n))


@dataclass(frozen=True)
class Timing:
    """Measured seconds for this input family. Never infer timings from file size."""
    item_s: float
    dispatch_s: float
    startup_s: float

    def __post_init__(self):
        if self.item_s <= 0 or not all(isfinite(x) and x >= 0 for x in
                                        (self.item_s, self.dispatch_s, self.startup_s)):
            raise ValueError("Expected positive item time and finite nonnegative overheads")

    def batch(self, remaining, workers, *, maximum, overhead_fraction):
        """Target a measured overhead share while leaving enough work for the last wave."""
        if not 0 < overhead_fraction < 1 or not _count(workers) or not _count(maximum):
            raise ValueError("Specify batch cost and positive limits")
        target = ceil(self.dispatch_s * (1 / overhead_fraction - 1) / self.item_s)
        return min(maximum, ceil(_count(remaining) / workers), max(1, target))

    def workers(self, count, limit):
        """Choose the smallest best estimate, including direct execution on ties."""
        if not _count(limit):
            raise ValueError("No execution capacity")
        count = _count(count)
        best, cost = 1, count * self.item_s
        for n in range(2, min(count, limit) + 1):
            estimate = self.startup_s + count * self.dispatch_s + ceil(count / n) * self.item_s
            if estimate < cost:
                best, cost = n, estimate
        return best
