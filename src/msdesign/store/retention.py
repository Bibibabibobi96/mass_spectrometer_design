"""Counterfactual omission of exact paths. No permissions, scheduling or file mutations."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .index import encode, read_index
from .locations import DataRoot
from .results import (RELIABILITY, Protection, Record, Reference, Size, _at, _claims,
                      _inspect, _replicas, usage)


@dataclass(frozen=True)
class Availability:
    online: tuple[str, ...]
    offline: tuple[str, ...]
    independent: int
    unknown_volumes: tuple[int, ...]

    @property
    def status(self):
        if "original" in self.online:
            return "original"
        if self.online:
            return "replica"
        return "reconnect" if self.offline else "incomplete"


@dataclass(frozen=True)
class Impact:
    results: tuple[Reference, ...]
    requirements: tuple[Protection, ...]
    before: Availability
    after: Availability
    recommended: int
    minimum: int
    losses: tuple[str, ...]


@dataclass(frozen=True)
class Preview:
    records: tuple[Record, ...]
    replicas: tuple[tuple[DataRoot, Record], ...]
    impacts: tuple[Impact, ...]
    selected: tuple[Path, ...]
    required: tuple[Path, ...]
    occupied: Size
    potential_by_volume: tuple[tuple[int, int], ...]
    restore: tuple[tuple[Path, int], ...]
    unavailable: tuple[Path, ...]
    unresolved: tuple[Path, ...]
    blockers: tuple[str, ...]

    @property
    def restore_bytes(self):
        if self.unavailable or self.unresolved or self.occupied.unaccounted:
            return None
        return sum(size for _, size in self.restore)


def _availability(sets, removed, devices):
    online, offline, domains, unknown = [], [], set(), set()
    for key, files in sets.items():
        if not files or any(f.path in removed for f in files):
            continue
        if all(f.status == "offline" for f in files):
            offline.append(key)
        if not all(f.status == "verified" for f in files):
            continue
        online.append(key)
        volumes = {f.stamp[0] for f in files}
        unknown.update(v for v in volumes if devices.get(v) is None)
        # Count only complete sets on known, separate failure domains. Never infer disks from letters.
        known = {devices.get(v) for v in volumes}
        if len(known) == 1 and None not in known:
            domains.update(known)
    return Availability(tuple(online), tuple(offline), max(len(domains), int(bool(online))), tuple(sorted(unknown)))


def _impact(refs, claims, locations, removed, devices):
    common = set.intersection(*(set(locations[r]) for r in refs))
    sets = {k: tuple(f for r in refs for f in locations[r][k].files) for k in sorted(common)}
    before = _availability(sets, (), devices)
    after = _availability(sets, removed, devices)
    goals = [RELIABILITY[p.policy] for p in claims] or [(1, 1)]
    recommended, minimum = (max(column) for column in zip(*goals))
    losses = []
    if any(f.path in removed for files in sets.values() for f in files):
        if any(p.pinned and any(f.path in removed for f in locations[p.result]["original"].files)
               for p in claims):
            losses.append("pinned original")
        if not after.online and any(p.online for p in claims):
            losses.append("online requirement")
        if not after.online:
            losses.append("no remaining verified set")
        elif after.independent < minimum:
            losses.append("insufficient independent sets")
    return Impact(refs, claims, before, after, recommended, minimum, tuple(losses))


def _space(files, selected):
    links, volumes, unresolved = defaultdict(list), defaultdict(int), []
    for p in selected:
        if p not in files or files[p].status != "verified":
            unresolved.append(p)
        else:
            links[files[p].stamp[:2]].append(p)
    for (volume, inode), paths in links.items():
        try:
            stat = paths[0].stat()
        except OSError:
            unresolved.extend(paths)
            continue
        now = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if not inode or now != files[paths[0]].stamp or stat.st_nlink < len(paths):
            unresolved.extend(paths)
        elif stat.st_nlink == len(paths):
            volumes[volume] += stat.st_size
    return tuple(sorted(volumes.items())), tuple(unresolved)


def _related(db, records, root, removed):
    def purpose(p):
        return p.owner, p.purpose, p.basis

    keys = {purpose(p) for r in records.values() for f in r.files for p in f.protections}
    groups = defaultdict(list)
    if removed and any(r.authoritative for r in records.values()):
        # A protected independent record may share an actual file with another producer.
        names = [p.relative_to(root).as_posix() for p in removed if p.is_relative_to(root)]
        owners = {r[0] for r in db.execute("""SELECT DISTINCT records.id FROM protections
            JOIN records ON records.id=protections.producer, json_each(records.products) AS file
            WHERE file.key COLLATE NOCASE IN (SELECT value FROM json_each(?))""", (encode(names),))}
        owners.update(p.parent.name for p in removed if p.parent.parent in (root/"results", root/"work"))
        others = owners.difference(r.producer for r in records.values())
        if others:
            keys.update(purpose(p) for r in _inspect(db, root, sorted(others), False)
                        for f in r.files if f.path in removed for p in f.protections)
    if keys:
        for claim in _claims(db.execute("SELECT requirement FROM protections")):
            if purpose(claim) in keys:
                groups[purpose(claim)].append(claim)
    return tuple(tuple(g) for g in groups.values())


def preview(root, items, *, remove=(), devices=None, required=()):
    """Assess the union at one producer. Select exact absolute paths, never folders or glob patterns.

    Items are references, or trial IDs for local working files. Devices maps verified volume
    numbers to common failure domains. This snapshot is not a clearance to operate.
    """
    root = Path(root).resolve()
    if isinstance(items, (str, Reference)):
        raise TypeError("List individual producers or references")
    items = tuple(dict.fromkeys(items))
    selected = tuple(dict.fromkeys(map(Path, remove)))
    removed = set(selected)
    if not items or not all(p.is_absolute() and ".." not in p.parts for p in selected):
        raise ValueError("Specify registered results and exact absolute paths")
    required = tuple(dict.fromkeys(map(Path, required)))
    locations, replicas, blockers, restore, unavailable = {}, [], [], {}, {}
    with read_index(root) as db:
        records = dict(zip(items, _inspect(db, root, items, True), strict=True))
        groups = _related(db, records, root, removed)
        extra = dict.fromkeys(c.result for g in groups for c in g if c.result not in records)
        if extra:
            records.update(zip(extra, _inspect(db, root, extra, True), strict=True))
        for ref, record in records.items():
            if not record.authoritative or record.state not in ("published", "recorded"):
                blockers.append(f"Unresolved producer: {record.producer}")
            if isinstance(ref, Reference):
                copies = locations[ref] = {"original": record}
                for location, stamps in _replicas(db, record):
                    copy = _at(root, record, location, stamps)
                    copies[location.id] = copy
                    replicas.append((location, copy))

    impacts = []
    for claims in groups:
        refs = tuple(dict.fromkeys(c.result for c in claims))
        impacts.append(_impact(refs, claims, locations, removed, devices or {}))
    single = {i.results[0] for i in impacts if len(i.results) == 1}
    impacts.extend(_impact((r,), (), locations, removed, devices or {}) for r in locations if r not in single)
    for impact in impacts:
        blockers.extend(impact.losses)
        if impact.after.status != "original":
            target = unavailable if impact.after.status == "incomplete" else restore
            for ref in impact.results:
                for f in records[ref].files:
                    # Restore to a separate destination. Do not budget an in-place patch.
                    if target is restore or f.path in removed or f.status != "verified":
                        target[f.path] = f.stamp[2]
    all_records = (*records.values(), *(r for _, r in replicas))
    scoped = {f.path for r in items if r in locations for copy in locations[r].values()
              for f in copy.files if f.status != "unrecorded"}
    files = {f.path: f for r in all_records for f in r.files if f.status != "unrecorded"}
    for path in required:
        if path not in scoped or files[path].status != "verified" or path in removed:
            blockers.append(f"Missing operation dependency: {path}")
            if path not in restore:
                unavailable[path] = None
    for path in selected:
        if file := files.get(path):
            if file.users:
                blockers.append(f"Active use: {path}")
            if path not in scoped:
                blockers.append(f"Unproven working copy or missing selection scope: {path}")
                unavailable[path] = None
    volumes, unresolved = _space(files, selected)
    if unresolved:
        blockers.append("Unverified selection")
    return Preview(tuple(records.values()), tuple(replicas), tuple(impacts), selected, required, usage(all_records),
                   volumes, tuple(restore.items()), tuple(unavailable), unresolved, tuple(dict.fromkeys(blockers)))


def cache_shortfall(cache_bytes, added_bytes, limit_bytes, target_bytes):
    """Growth above the high water mark, measured back to the requested low water mark."""
    if not 0 <= target_bytes < limit_bytes or min(cache_bytes, added_bytes) < 0:
        raise ValueError("Specify cache usage, growth and target below limit")
    total = cache_bytes + added_bytes
    return total - target_bytes if total > limit_bytes else 0
