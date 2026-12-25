"""Growth estimates and one local decision across all affected volumes."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
import json
import os
from pathlib import Path
import shutil
from statistics import median_high
from threading import RLock
from uuid import uuid4

from ..invocations.operation import Growth
from ..store.commitments import commitments
from ..store.index import attempt, decode, has_index, outstanding, snapshot, space_samples
from ..store.locations import directory
from . import ownership
from .monitoring import workspace_sample
from .resources import _count, additional_bytes, local_budget

_GIB = 1 << 30


def _policy():
    try:
        return json.loads((ownership._directory()/"space.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


@dataclass(frozen=True)
class Estimate:
    parts: tuple[Growth, ...]
    peak: int | None
    final: int | None
    retained: int | None
    observed: int = 0
    example: str | None = None
    exploratory: bool = False
    typical: int | None = None
    bound: int | None = None
    conditions: tuple = ()


def estimate(parts, *, allowance=None, samples=()):
    """Plan conservatively. Incomplete observations can raise the floor but never close an unknown."""
    parts = tuple(parts)
    known = sum(p.peak or p.final or p.retained or 0 for p in parts)
    unknown = any(p.peak is None for p in parts)
    final = sum(p.final or p.retained or 0 for p in parts)
    retained = sum(p.retained or 0 for p in parts)
    high, example, measured, lower = 0, None, [], 0
    for ident, status, data in samples:
        value = data.get("observed", 0)
        if value > high:
            high, example = value, ident
        if status == "published" and data.get("coverage") == "sampled":
            measured.append(value)
            final = max(final, data["final"])
        elif value > data["plan"]:
            lower = max(lower, value)
    missing = unknown and not any(measured) or lower > max(known, max(measured, default=0))
    typical = median_high(measured) if measured else None
    if allowance is not None and _count(allowance) < max(known, high):
        raise ValueError("Exploration allocation below the known or observed requirement")
    if missing and (not allowance or allowance <= max(known, high)):
        return Estimate(parts, None, None, None, high, example, typical=typical)
    peak = max(known, high, allowance or 0)
    # For unknown end growth reserve the full plan through the next safe stop.
    bound = known if high <= known and all(p.basis in ("known", "bounded") for p in parts) else None
    return Estimate(parts, peak, peak if missing else final,
                    None if any(p.retained is None for p in parts) else retained, high, example, missing,
                    typical, bound)


def forecast(one, count, *, concurrent=1, shared=()):
    """One producer per actual shared prerequisite. Keep completed outputs between waves."""
    if not _count(concurrent):
        raise ValueError("Specify a positive width")
    shared = tuple(shared)
    if count is None or (count and one.peak is None) or any(s.peak is None for s in shared):
        return Estimate((), None, None, None)
    width = min(_count(count), concurrent)
    peak = final = retained = 0
    for s in shared:
        peak = max(peak, final+s.peak)
        final += s.final
        retained = None if None in (retained, s.retained) else retained+s.retained
    if not count:
        return Estimate((), peak, final, retained)
    peak = max(peak, final+(count-width)*one.final+width*one.peak)
    kept = None if None in (retained, one.retained) else retained+count*one.retained
    return Estimate((), peak, final+count*one.final, kept)


def allocation_unit(folder):
    """Allocation increment of the target filesystem, including mounted volumes."""
    if os.name == "nt":
        import win32file
        mount = win32file.GetVolumePathName(str(folder))
        sectors, size, *_ = win32file.GetDiskFreeSpace(mount)
        return sectors*size
    return os.statvfs(folder).f_frsize


def _volume(path):
    folder = Path(path).resolve()
    while not folder.exists():
        if folder.parent == folder:
            raise FileNotFoundError(folder)
        folder = folder.parent
    if folder.is_file():
        folder = folder.parent
    device = folder.stat().st_dev
    if os.name == "nt":
        import ctypes as c
        api = c.WinDLL("kernel32", use_last_error=True)
        free, total, physical = (c.c_ulonglong() for _ in range(3))
        # Volume mount points need not coincide with the drive-letter root.
        mount = c.create_unicode_buffer(32768)
        if (not api.GetVolumePathNameW(str(folder), mount, len(mount))
                or not api.GetDiskFreeSpaceExW(str(folder), c.byref(free), c.byref(total), c.byref(physical))):
            raise c.WinError(c.get_last_error())
        if api.GetDriveTypeW(mount.value) != 3:
            raise ValueError("A verified local fixed volume is required")
        size, available = total.value, min(free.value, physical.value)
    else:
        size, _, available = shutil.disk_usage(folder)
    system = Path(os.environ.get("SystemRoot", "/")).stat().st_dev == device
    rate, low, high = (5, 32, 128) if system else (3, 16, 64)
    floor = min(high, max(low, (size*rate+100*_GIB-1)//(100*_GIB)))*_GIB
    return str(device), available, floor


def volume_free(paths):
    """Actual caller-visible space by affected volume, independent of forecasts."""
    volumes = {}
    for path in set(paths):
        if str(path.stat().st_dev) not in volumes:
            device, available, _ = _volume(path)
            volumes[device] = available
    return volumes


def _volumes(space, reserved, keep_free):
    result = {}
    volume = cache(_volume)
    for kind, amounts in (("peak", space), ("reserved", reserved), ("keep_free", keep_free)):
        for path, size in (amounts or {}).items():
            dev, free, floor = volume(path)
            if kind != "peak" and dev not in result:
                continue
            v = result.setdefault(dev, dict(path=str(Path(path).absolute()), device=dev, free=free, default=floor,
                                             peak=0, reserved=0, keep_free=floor, pressure=False))
            v["free"] = min(v["free"], free)
            if kind == "keep_free":
                v[kind] = max(v[kind], _count(size))
            else:
                v[kind] += _count(size)
    return result


class SpaceError(RuntimeError):
    """Insufficient or uncertain space. Check the operation record for any work already admitted."""


def _balance(rows, volumes, owner, study):
    # A complete study holds only its unused portion in addition to live children.
    allocated = {}
    held = 0
    for row in rows.values():
        if row["study"]:
            continue
        for dev, part in row["volumes"].items():
            if row["owner"] == owner:
                held += part["peak"]
            key = row["parent"], dev
            allocated[key] = allocated.get(key, 0)+part["peak"]
            if dev in volumes:
                v = volumes[dev]
                v["pressure"] |= row["risk"]
                v["reserved"] += part["remaining"]
                v["keep_free"] = max(v["keep_free"], part["floor"])
    for key, row in rows.items():
        if not row["study"]:
            continue
        for dev, part in row["volumes"].items():
            unused = max(0, part["remaining"]-allocated.get((key, dev), 0))
            if key == study:
                held += unused
            if dev in volumes:
                v = volumes[dev]
                v["keep_free"] = max(v["keep_free"], part["floor"])
                if key == study:
                    v["included"] = unused
                else:
                    v["reserved"] += unused
    for v in volumes.values():
        v["after"] = v["free"]-v["keep_free"]-v["reserved"]-max(v.get("included", 0), v["peak"])
        v["shortfall"] = max(0, -v["after"])
    return held


def space_preview(space, *, reserved=None, keep_free=None):
    return Space(reserved=reserved, keep_free=keep_free).preview(space)


class Space:
    """Share one policy across a study's existing local and native entry points."""
    def __init__(self, *, reserved=None, keep_free=None, exploration=None, budget=None, used=0):
        self.reserved, self.keep_free = dict(reserved or {}), dict(keep_free or {})
        self.exploration = dict(exploration or {})
        self.budget = None if budget is None else _count(budget)
        self.used = _count(used)
        self._id, self._study = uuid4().hex, None
        self._lock = RLock()

    def estimate(self, root, op, *, instances=1, available=local_budget):
        samples = tuple(space_samples(root, op.method, op.scale)) if op.scale and has_index(root) else ()
        conditions = ()
        if op.kind == "solve" and any(p.peak is None for p in op.growth):
            # Changed parallelism or lower headroom can move matrix work out of core.
            room = available()
            conditions = (instances, room.memory_bytes, room.commit_bytes)
            samples = tuple((key, state, data) for key, state, data in samples
                            if (old := data.get("conditions")) and old[0] == instances and
                            all(None not in (a, b) and a >= b for a, b in zip(conditions[1:], old[1:])))
        plan = estimate(op.growth, allowance=op.allowance, samples=samples)
        if plan.peak is None and op.allowance is None:
            allowance = self.exploration.get(op.method) or _policy().get("exploration", {}).get(op.method)
            if allowance is not None:
                plan = estimate(op.growth, allowance=allowance, samples=samples)
        if conditions:
            return replace(plan, conditions=(1 if plan.exploratory else instances, *conditions[1:]))
        return plan

    def _check(self, rows, amounts, *, exploratory):
        if self._study and self._study not in rows:
            raise SpaceError("Missing active study")
        volumes = _volumes(amounts, self.reserved, self.keep_free)
        floors = _policy().get("keep_free", {})
        for dev, v in volumes.items():
            v["keep_free"] = max(v["keep_free"], _count(floors.get(dev, 0)))
        held = _balance(rows, volumes, self._id, self._study)
        alone = any(not r["study"] and (exploratory or r["exploratory"]) for r in rows.values())
        left = None if self.budget is None else self.budget-self.used-held
        shortfall = 0 if left is None else max(0, additional_bytes(volumes.values())-left)
        for v in volumes.values():
            v["exclusive"] = alone
            v["budget_left"] = left
            v["budget_shortfall"] = shortfall
        return tuple(volumes.values())

    def preview(self, amounts, *, exploratory=False):
        with self._lock, commitments(ownership._directory()) as rows:
            return self._check(rows, amounts, exploratory=exploratory)

    def preview_restore(self, impact, destination, *, scratch):
        """Include staging peaks explicitly. Never credit hypothetical future releases."""
        size = impact.restore_bytes
        if size is None:
            raise SpaceError("No complete recovery set")
        amounts = dict(scratch)
        amounts[destination] = _count(amounts.get(destination, 0)) + size
        return self.preview(amounts)

    @staticmethod
    def progress():
        with commitments(ownership._directory()) as rows:
            return snapshot(rows)

    @property
    def binding(self):
        """Runtime budget and optional outer reservation, independent of the scientific request."""
        return self._id, self._study

    @property
    def in_study(self):
        return self._study is not None

    def _claim(self, amounts, *, root=None, study=False, exploratory=False, token=None):
        if not amounts:
            return None
        import psutil
        token = token or uuid4().hex
        created = psutil.Process().create_time()
        with self._lock, commitments(ownership._directory(), write=True) as rows:
            if token in rows:
                raise SpaceError("Existing space commitment")
            volumes = self._check(rows, amounts, exploratory=exploratory)
            for v in volumes:
                if v["exclusive"]:
                    raise SpaceError("Run an unmeasured allocation alone")
                if v["pressure"] or v["shortfall"]:
                    raise SpaceError(f"Disk pressure or insufficient space: {v}")
                if v["budget_shortfall"]:
                    raise SpaceError(f"Study disk budget exceeded by {v['budget_shortfall']} bytes")
            rows[token] = dict(owner=self._id, parent=self._study, study=study, pid=os.getpid(), created=created,
                               budgeted=self.budget is not None,
                               root=str(root) if root else None, trial=None, risk=False, exploratory=exploratory,
                               volumes={v["device"]: dict(peak=v["peak"], remaining=v["peak"],
                                                         floor=v["keep_free"], path=v["path"]) for v in volumes})
        return token

    @contextmanager
    def study(self, amounts):
        """Optional complete commitment. Ordinary scans claim only the next independent work."""
        with self._lock:
            if self._study or not amounts:
                raise ValueError("Specify one complete study")
            self._study = self._claim(amounts, study=True)
        try:
            yield self
        finally:
            with self._lock:
                self._end(self._study)
                self._study = None

    def _end(self, token, *, disk=None, unused=False, trial=None):
        if token is None:
            return
        # Make the handoff from in-flight to spent indivisible for callers sharing this budget.
        with self._lock:
            with commitments(ownership._directory(), write=True) as rows:
                if trial:
                    if token not in rows:
                        return
                    row = rows[token]
                    if row["root"] != trial[0] or row["trial"] not in (None, trial[1]):
                        raise ValueError("Mismatched storage and trial")
                foreign = rows[token]["owner"] != self._id
                if not foreign:
                    charged = _debit(rows, token, disk, unused)
                elif not trial:
                    raise ValueError("Different space owner")
            if not foreign:
                self.used += charged
                return
        self.reconcile(token, evidence="Verified terminal trial", stopped=True)

    @contextmanager
    def transfer(self, token, amounts, destination, payload):
        """One allocation across volumes, including a directory renamed during the transfer."""
        dev = _volume(destination)[0]
        self._claim(amounts, token=token)
        disk = dict(device=dev, plan=payload, final=0)

        def written(size, *, check=True):
            disk["final"] = size
            if not check:
                return
            self._update(token, dev, payload, trial=None, observed=size, credit=size, check=amounts)

        try:
            yield written
        finally:
            self._end(token, disk=disk)

    @contextmanager
    def writing(self, path, *parts, allowance=None):
        """Scope for an independent large conversion, export or local file writer."""
        plan = estimate(parts, allowance=allowance)
        if plan.peak is None:
            raise SpaceError("Specify a basis or exploration allocation")
        path = Path(path).resolve()
        fresh = not path.exists()
        token = self._claim({path: plan.peak}, exploratory=plan.exploratory)
        try:
            yield plan
        finally:
            disk = None
            if fresh and path.exists() and path.resolve() == path:
                size = workspace_sample(path)[0] if path.is_dir() else path.stat().st_size
                disk = dict(device=_volume(path)[0], plan=plan.peak, final=size)
            self._end(token, disk=disk)

    def _update(self, token, dev, plan, *, trial, observed=0, credit=0, finishing=False, check=None):
        """Only credit current, attributable allocation against its own request."""
        with self._lock, commitments(ownership._directory(), write=True) as rows:
            row = rows[token]
            if row["owner"] != self._id or row["trial"] not in (None, trial):
                raise ValueError("Different space owner or trial")
            row["trial"] = trial
            row["current"] = observed
            part = row["volumes"][dev]
            previous = max(plan, row.get("observed", 0))
            row["observed"] = max(row.get("observed", 0), observed)
            row["risk"] = row["observed"] > plan
            need = max(previous, observed)
            part["peak"] += need-previous
            part["remaining"] = part["peak"]-need + (0 if finishing else max(0, need-credit))
            if check:
                view = self._check(rows, dict.fromkeys(check, 0), exploratory=False)
        if check and any(v["shortfall"] or v["pressure"] or v["budget_shortfall"] for v in view):
            raise SpaceError("Review disk pressure before continuing")

    def _recovery_record(self, token):
        row = self.progress().get(token)
        if row and row["owner"] != self._id and row.get("budgeted") and _alive(row):
            raise SpaceError("Use the original live space budget for recovery")
        return row

    def reconcile(self, token, *, evidence, stopped, missing_ok=False):
        """Explicit evidence for unregistered or stopped writers. Never resolve a scientific trial here."""
        if stopped is not True or not evidence.strip():
            raise ValueError("Confirm writers, descendants and remaining work")
        old = self._recovery_record(token)
        if old is None:
            if missing_ok:
                return
            raise KeyError(token)
        if not old["trial"] or old["pid"] != os.getpid():
            import psutil
            if _alive(old):
                raise RuntimeError("Space owner still alive")
            for proc in psutil.process_iter(["ppid"]):
                try:
                    if proc.info["ppid"] == old["pid"] and proc.create_time() >= old["created"]:
                        raise RuntimeError("Check remaining writer processes")
                except psutil.NoSuchProcess:
                    pass
        if any(_volume(p["path"])[0] != dev for dev, p in old["volumes"].items()):
            raise RuntimeError("Verify original volumes")
        disk = None
        if old["root"]:
            root = Path(old["root"]).resolve(strict=True)
            if old["trial"]:
                row = attempt(root, old["trial"])
                if row["status"] not in ("not_started", "published", "failed"):
                    raise RuntimeError("Reconcile or publish the native trial first")
                work = directory(root, old["trial"], published=row["status"] == "published")
                if row["status"] != "not_started" and not work.is_dir():
                    raise RuntimeError("Check original workspace")
                usage = decode(row["usage"]) if row["usage"] else {}
                disk = usage.get("disk")
                if not disk or disk["token"] != token:
                    raise RuntimeError("Mismatched space commitment")
                ownership.check_idle((), pid=row["pid"], created=usage.get("created_s"), work=work)
            elif outstanding(root):
                raise RuntimeError("Check pending native work before releasing space")
        with self._lock:
            with commitments(ownership._directory(), write=True) as rows:
                if snapshot(rows[token]) != old or any(r["parent"] == token for r in rows.values()):
                    raise RuntimeError("Outstanding or changed workspace")
                charged = _debit(rows, token, disk)
            if old["owner"] == self._id:
                self.used += charged


def _alive(row):
    import psutil
    try:
        return psutil.Process(row["pid"]).create_time() == row["created"]
    except psutil.NoSuchProcess:
        return False


def _debit(rows, token, disk, unused=False):
    row = rows.pop(token)
    if row["study"] or unused:
        return 0
    pools = rows.get(row["parent"], {}).get("volumes", {})
    charged = 0
    for dev, part in row["volumes"].items():
        value = part["peak"]
        if disk and dev == disk.get("device") and "final" in disk:
            value += disk["final"]-max(disk["plan"], row.get("observed", 0))
        if dev in pools:
            pools[dev]["remaining"] = max(0, pools[dev]["remaining"]-value)
        charged += value
    return charged
