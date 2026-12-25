"""Counterfactual omission of exact paths. No permissions, scheduling or file mutations."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .assets import receipt
from .index import decode, read_index
from .locations import DataRoot
from .results import ArchiveLocation, RELIABILITY, Protection, Record, Reference, Size, _Inventory, usage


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
    replicas: tuple[tuple[DataRoot | ArchiveLocation, Record], ...]
    impacts: tuple[Impact, ...]
    selected: tuple[Path, ...]
    required: tuple[Path, ...]
    occupied: Size
    potential_by_volume: tuple[tuple[int, int], ...]
    restore: tuple[tuple[Path, int], ...]
    unavailable: tuple[Path, ...]
    unresolved: tuple[Path, ...]
    blockers: tuple[str, ...]
    working: tuple[tuple[Path, Path, tuple], ...]
    technical: tuple = ()

    @property
    def technical_only(self):
        allowed = {p for p, _, _ in self.working}
        approved = {ref for ref, *_ in self.technical}
        selected = set(self.selected)
        for r in self.records:
            if r.selection and (affected := selected.intersection(f.path for f in r.files)):
                if r.selection not in approved:
                    return False
                allowed.update(affected)
        return bool(selected) and allowed == selected

    @property
    def restore_bytes(self):
        if self.unavailable or self.unresolved or self.occupied.unaccounted:
            return None
        return sum(size for _, size in self.restore)

    def selected_files(self, root):
        """Only original trial products affect reuse of a native trial as a whole."""
        removed = set(self.selected)
        for record in (*self.records, *(r for _, r in self.replicas)):
            for f in record.files:
                if f.path in removed and f.status == "verified":
                    folder = f.path.parent
                    trial = folder.name if f.product and folder.parent in (root/"results", root/"work") else None
                    yield f, trial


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


def _impact(refs, claims, locations, removed, devices, disposable):
    common = set.intersection(*(set(locations[r]) for r in refs))
    sets = {k: tuple(f for r in refs for f in locations[r][k].files) for k in sorted(common)}
    before = _availability(sets, (), devices)
    touched = removed and any(f.path in removed for files in sets.values() for f in files)
    after = _availability(sets, removed, devices) if touched else before
    zero = all(r in disposable for r in refs)
    goals = [RELIABILITY[p.policy] for p in claims] or [(0, 0) if zero else (1, 1)]
    recommended, minimum = (max(column) for column in zip(*goals))
    losses = []
    if touched:
        if any(p.pinned and any(f.path in removed for f in locations[p.result]["original"].files)
               for p in claims):
            losses.append("pinned original")
        if not after.online and any(p.online for p in claims):
            losses.append("online requirement")
        if not after.online and (not zero or minimum):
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
        first = files[paths[0]]
        if (not inode or not first.links or first.links < len(paths)
                or any(files[p].links != first.links or files[p].stamp != first.stamp for p in paths)):
            unresolved.extend(paths)
        elif first.links == len(paths):
            volumes[volume] += first.stamp[2]
    return tuple(sorted(volumes.items())), tuple(unresolved)


def _working(view, records, removed):
    """Only exact, single-role copies of current local products or active cross-batch inputs."""
    adopted = {f.path for r in records.values() if r.kind == "record" for f in r.files}
    for record in records.values():
        if not record.authoritative or record.state != "published" or record.selection:
            continue
        for f in record.files:
            if (f.path not in removed or not f.copy or f.product or not f.source or f.links != 1
                    or f.status != "verified" or f.protections or f.adjusted_from):
                continue
            source = Path(f.source)
            if f.path in adopted or source in removed or not f.receipt or not f.receipt.startswith("managed:"):
                continue
            stamp = ()
            if source.parent.parent == view.root/"results":
                info = view._production(source.parent.name)
                if (info and info[0].state == "published"
                        and f.receipt == receipt(view.batch, source.parent.name, source.name)):
                    stamp = info[2].get(source.name)
            elif "bindings" in view.tables:
                row = view.db.execute("SELECT stamp FROM frozen_inputs WHERE path=? AND digest=? AND retired=0",
                                      (str(source), f.receipt)).fetchone()
                if row:
                    stamp = decode(row[0])
            if stamp and view._probe(source) == (list(stamp), 1) and stamp[2] == f.stamp[2]:
                yield f.path, source, tuple(stamp)


def _technical(view, records, removed, methods):
    """A cache label or a cheap-looking suffix never qualifies a result for last-copy disposal."""
    if "technical" not in view.tables:
        return
    for ref, record in records.items():
        if not isinstance(ref, Reference) or not record.task:
            continue
        if not record.files or any(
                f.path not in removed or f.users or f.status != "verified" or f.links != 1 or
                any(p.pinned or p.online or p.reason not in ("reuse", "temporary")
                    or RELIABILITY[p.policy][1] for p in f.protections) for f in record.files):
            continue
        if record.sources and record.method not in methods:
            continue
        sources = [f for s in record.sources for f in view.read(s, verify=True).files]
        if any(f.status != "verified" or f.path in removed or f.links != 1 for f in sources):
            continue
        yield ref, record.task, record.method, tuple((f.path, f.stamp) for f in sources)


def _affected(view, records, removed, methods):
    # The same path join finds both protection groups and later adoptions of a working copy.
    groups, related = view.related(records, removed)
    for ref in (*related, *(claim.result for group in groups for claim in group)):
        if ref not in records:
            records[ref] = view.read(ref, verify=True)
    if not removed:
        return groups, (), ()
    return groups, tuple(_working(view, records, removed)), tuple(_technical(view, records, removed, methods))


def reclaimable(root, items, task, required, methods):
    """Inspect named candidates once. Only the final union needs an omission assessment."""
    with read_index(root) as db:
        view = _Inventory(db, root)
        records = {item: view.read(item, verify=True) for item in items}
        named = tuple(records.values())
        paths = {f.path for r in named for f in r.files if f.status == "verified" and not f.users
                 and f.path not in required and (r.task == task if r.selection else f.copy and not f.product)}
        _, working, technical = _affected(view, records, paths, methods)
        return named, {p for p, _, _ in working}, {ref for ref, t, *_ in technical if task == t}


def preview(root, items, *, remove=(), devices=None, required=(), methods=(), _whole=None, _prior=None):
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
        view = _Inventory(db, root, prior=_prior)
        records = {item: view.read(item, verify=True) for item in items}
        groups, working, technical = _affected(view, records, removed, methods)
        disposable = {t[0] for t in technical}
        for ref, record in records.items():
            saved = isinstance(ref, Reference) and ref.output == "saved" and record.state == "failed"
            if not record.authoritative or (record.state not in ("published", "recorded") and not saved):
                blockers.append(f"Unresolved producer: {record.producer}")
            if isinstance(ref, Reference):
                copies = locations[ref] = {"original": record}
                for location, stamps in view.replicas(record).items():
                    whole = isinstance(location, ArchiveLocation) and (location.root, location.version) == _whole
                    prior = bool(_prior and whole)
                    copy = view.at(record, location, stamps, projected=prior)
                    if (isinstance(location, ArchiveLocation) and not whole
                            and any(f.path in removed for f in copy.files)):
                        blockers.append("Cannot remove individual archive members")
                    copies[location.id] = copy
                    replicas.append((location, copy))

    impacts = []
    for claims in groups:
        refs = tuple(dict.fromkeys(c.result for c in claims))
        impacts.append(_impact(refs, claims, locations, removed, devices or {}, disposable))
    single = {i.results[0] for i in impacts if len(i.results) == 1}
    impacts.extend(_impact((r,), (), locations, removed, devices or {}, disposable) for r in locations if r not in single)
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
    scoped.update(path for path, _, _ in working)
    files = {}
    for record in all_records:
        for f in record.files:
            # One valid projection must not hide a conflicting registration for that path.
            if f.status != "unrecorded" and (f.status != "verified" or f.path not in files):
                files[f.path] = f
    for path in required:
        if path not in scoped or files[path].status != "verified" or path in removed:
            blockers.append(f"Missing operation dependency: {path}")
            if path not in restore:
                unavailable[path] = None
    for path in selected:
        if file := files.get(path):
            if file.links != 1:
                blockers.append(f"Not an independent file: {path}")
            if file.users:
                blockers.append(f"Active use: {path}")
            if path not in scoped:
                blockers.append(f"Unproven working copy or missing selection scope: {path}")
                unavailable[path] = None
    volumes, unresolved = _space(files, selected)
    if unresolved:
        blockers.append("Unverified selection")
    return Preview(tuple(records.values()), tuple(replicas), tuple(impacts), selected, required, usage(all_records),
                   volumes, tuple(restore.items()), tuple(unavailable), unresolved, tuple(dict.fromkeys(blockers)),
                   working, technical)


def cache_shortfall(cache_bytes, added_bytes, limit_bytes, target_bytes=None):
    """Growth above the high water mark, measured back to the requested low water mark."""
    if target_bytes is None:
        target_bytes = limit_bytes*7//10
    if not 0 <= target_bytes < limit_bytes or min(cache_bytes, added_bytes) < 0:
        raise ValueError("Specify cache usage, growth and target below limit")
    total = cache_bytes + added_bytes
    return total - target_bytes if total > limit_bytes else 0
