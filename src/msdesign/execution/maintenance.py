"""Bounded maintenance decisions and recovery. No scientific, solver or GUI dependencies."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
from time import time
from typing import Mapping
from uuid import UUID, uuid4

from ..store.archives import Check, Member, RestoreSource, Selection, check_archive, check_tree, inspect_archive, recovery, reselect
from ..store.assets import file_info
from ..store.index import batch_id, encode, operation_status, save_operation, snapshot
from ..store.locations import DataRoot
from ..store.publishing import (checkpoint, checkpoints, confirm_folder, copy_member, index_allowances, prepare_manifest,
                                publish_archive, published_archive, register_archive, staging, verify_member)
from ..store.results import ArchiveLocation, Reference, inventory, usage
from ..store.retention import Preview, cache_shortfall, preview
from ..store.disposal import change, check_budget, confirm, isolated, member, protect_inputs, safeguard, watch
from .ownership import _exclusive
from .resources import _count
from .space import Space, allocation_unit, volume_free


def _key(facts):
    return sha256(encode(facts).encode()).hexdigest()


def _impact(review):
    """Bind material evidence only. A different display order or free space is immaterial."""
    records = (*review.records, *(r for _, r in review.replicas))
    files = sorted({encode((str(f.path), f.stamp, f.links, f.status, f.product, f.copy, f.users))
                    for r in records for f in r.files})
    holds = sorted(encode((sorted(map(encode, i.requirements)), i.minimum, i.after.independent,
                           sorted(i.after.online), sorted(i.losses))) for i in review.impacts)
    producers = sorted(encode((r.selection, r.producer, r.state, r.method)) for r in review.records)
    return _key((producers, files, holds, sorted((str(p), str(s), stamp) for p, s, stamp in review.working),
                 [(r, t, m, [(str(p), s) for p, s in inputs]) for r, t, m, inputs in review.technical]))


@dataclass(frozen=True, slots=True)
class Plan:
    id: str
    action: str
    owner: Path
    scope: Mapping
    review: Selection | Check | Preview | tuple[Preview, ...]
    destination: DataRoot | None
    changes: tuple[Path, ...]
    volumes: tuple
    blockers: tuple[str, ...]

    key: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "key", _key(self.scope))


def _plan(owner, action, review, selected, facts, *, destination=None, target=None, amount=0,
          changes=(), scratch=None, space=None, blockers=(), operation=None, indexes=None):
    owner = Path(owner).resolve(strict=True)
    reasons = list(blockers)
    amounts = {Path(p).absolute(): _count(n) for p, n in (scratch or {}).items()}
    scope = dict(owner=batch_id(owner, require_owner=True), action=action, selected=selected,
                 facts=_key(facts), scratch=sorted((str(p), n) for p, n in amounts.items()))
    if target is not None:
        if target.exists() or target.is_symlink():
            reasons.append("Destination already exists")
        root = destination.path
        stamp = root.stat()
        scope["destination"] = destination.id, str(target), stamp.st_dev, stamp.st_ino
        if amount or indexes is not None:
            amounts[target] = amounts.get(target, 0) + amount
    if isinstance(review, Check):
        scope["archive"] = str(review.archive.folder), review.archive.version, review.purpose
    elif isinstance(review, Selection):
        scope["archive"] = review.id
    if indexes is not None:
        for path, size in indexes.items():
            amounts[path] = amounts.get(path, 0) + size
        scope["allocation"] = sorted((str(p), n) for p, n in amounts.items())
        scope["storage_bytes"] = amount
        scope["content_bytes"] = amount
    volumes = (space or Space()).preview(amounts) if amounts else ()
    if any(v["exclusive"] or v["pressure"] or v["shortfall"] or v["budget_shortfall"] for v in volumes):
        reasons.append("Insufficient headroom or conflicting reservation")
    scope["bytes"] = sum(amounts.values())
    return Plan(operation or uuid4().hex, action, owner, snapshot(scope), review, destination, tuple(changes),
                snapshot(volumes), tuple(dict.fromkeys(reasons)))


def preview_archive(owner, selection, destination, *, migrate=False, scratch=None, space=None):
    """Migration starts with an independent archive. Source retirement requires a separate decision."""
    if selection.inputs:
        raise ValueError("Use a restoration plan")
    return _creation(owner, selection, destination, "migrate" if migrate else "archive", scratch, space, {})


def _selection_facts(selection):
    if selection.inputs:
        return selection.recipe(), sorted((n, f.stamp) for n, f in selection.files.items())
    return selection.recipe(), sorted(_impact(r) for r in selection.reviews)


def _creation(owner, selection, destination, action, scratch, space, saved):
    if UUID(hex=selection.id).hex != selection.id:
        raise ValueError("Invalid archive identity")
    target = destination.location("studies" if selection.inputs else "archives", selection.id)
    changes = (target/selection.manifest, *(target/n for n in selection.files))
    sizes = [f.stamp[2] for n, f in selection.files.items() if n not in saved]
    description = 0
    if "ready" not in saved:
        description = selection.description_bytes
        sizes.append(description)
    unit = allocation_unit(destination.path)
    remaining = sum((size+unit-1)//unit*unit for size in sizes)
    estimates = index_allowances(owner, selection.roots, selection.items, description_bytes=description)
    plan = _plan(owner, action, selection, selection.selected, _selection_facts(selection),
                 destination=destination, target=target, changes=changes, scratch=scratch, space=space,
                 amount=remaining, indexes=estimates, blockers=selection.blockers)
    return replace(plan, scope=snapshot(dict(plan.scope, content_bytes=sum(sizes), unit=unit)))


def preview_resume(owner, ident, *, space=None):
    """Plan only the remaining work of a confirmed stopped writer, even after a cold restart."""
    old = operation_status(owner, ident)
    if not old or old["state"] != "failed" or "archive_job" not in old["result"]:
        raise ValueError("Require a stopped archive operation")
    job = old["result"]["archive_job"]
    first = operation_status(owner, job)
    saved = checkpoints(owner, job)
    if not saved or first["scope"]["owner"] != batch_id(owner, require_owner=True):
        raise ValueError("No pending archive at this owner")
    scope, recipe = first["scope"], saved["recipe"]
    root_id, path, device, inode = scope["destination"]
    target = Path(path)
    destination = DataRoot(root_id, target.parents[1])
    stamp = destination.path.stat()
    if ((stamp.st_dev, stamp.st_ino) != (device, inode)
            or destination.location("studies" if "restore" in recipe else "archives", recipe["id"]) != target):
        raise ValueError("Archive destination changed")
    stage = destination.path/".staging"/job
    pending = tuple(k for k in recipe["roots"] if "registered/"+k not in saved)
    copy = verify = ()
    if target.exists():
        if "ready" not in saved or stage.exists():
            raise ValueError("Ambiguous publication")
        archive = confirm_folder(target, device, saved)
        review = check_archive(target, expected=archive.version)
        estimates = index_allowances(owner, {k: recipe["roots"][k] for k in pending}, archive.items)
        plan = _plan(owner, "register", review, pending, (job, archive.version, pending),
                     indexes=estimates, space=space,
                     destination=destination, changes=[Path(recipe["roots"][k])/"index.sqlite" for k in pending])
    else:
        if "published" in saved:
            raise ValueError("Missing published archive")
        if "stage" in saved:
            staging(destination, job, saved)
        selection = reselect(recipe)
        copy = tuple(n for n in selection.files if n not in saved)
        verify = tuple(n for n in selection.files if "verified/"+n not in saved)
        plan = _creation(owner, selection, destination, "resume", dict(scope["scratch"]), space, saved)
        if plan.scope["facts"] != scope["facts"]:
            raise ValueError("Archive scope changed")
    return replace(plan, scope=snapshot(dict(plan.scope, resume=ident, job=job, remaining=pending,
                                             copy=copy, verify=verify, checkpoint=_key(saved))))


def preview_restore(owner, folder, destination, *, purpose=(), expected=None, selected=(), scratch=None, space=None):
    """Use one archive or explicitly named RestoreSources. No implicit dependency search."""
    if isinstance(folder, Mapping):
        if purpose or expected is not None or selected or not all(isinstance(v, RestoreSource) for v in folder.values()):
            raise ValueError("Specify selection and version per source")
        sources = folder
    else:
        purposes = (purpose,) if isinstance(purpose, str) else tuple(purpose)
        sources = {"": RestoreSource(folder, purposes, expected, tuple(selected))}
    return _creation(owner, recovery(sources), destination, "restore", scratch, space, {})


def preview_verify(owner, folder, *, purpose=None, expected=None):
    check = check_archive(folder, purpose, expected=expected)
    a = check.archive
    missing = [f"{m.status}: {m.path}" for m in check.members if not m.stamp or m.status == "conflict"]
    selected = check.requirements["requires"] if purpose else tuple(a.items)
    return _plan(owner, "verify", check, selected, (str(a.folder), a.version, purpose, check.members),
                 blockers=missing)


def preview_release(owner, items, paths, *, action="release", required=(), devices=None,
                    destination=None, methods=()):
    """Pick exact exits, never wildcard paths. Methods name available deterministic rebuilders."""
    if isinstance(items, (str, Reference)) or action not in ("release", "quarantine", "purge"):
        raise ValueError("Specify disposition and individual results")
    if (action == "quarantine") != (destination is not None):
        raise ValueError("Only quarantine takes a destination")
    return _exit(owner, action, destination, devices, items=tuple(sorted(set(items), key=encode)),
                 paths=tuple(sorted(set(map(Path, paths)))), required=tuple(sorted(map(str, required))),
                 methods=tuple(sorted(set(methods))))


def preview_retire(owner, publication, producers, *, devices=None, alternative=None):
    """Withdraw a whole published archive, with every original authority online."""
    return _exit(owner, "quarantine", None, devices, publication=publication, producers=producers,
                 alternative=alternative)


def preview_reclaim(owner, items, *, task, methods=(), growth=0, high=None, low=None,
                    demand=None, space=None, costly=False, required=()):
    """Select from named producers in one task. No global search or credit against future writes."""
    if not isinstance(task, str) or not task.strip() or type(costly) is not bool or low is not None and high is None:
        raise ValueError("Specify a task, explicit cost permission and consistent cache limits")
    items, methods, required = tuple(dict.fromkeys(items)), tuple(methods), set(map(Path, required))
    if any(not p.is_absolute() or ".." in p.parts for p in required):
        raise ValueError("Specify absolute paths for upcoming work")
    records = inventory(owner, items, verify=True)
    paths = {f.path for r in records for f in r.files if f.status == "verified" and not f.users and f.path not in required
             and (not r.selection and f.copy and not f.product or r.selection and r.task == task)}
    candidates = preview(owner, items, remove=paths, methods=methods)
    working = {p for p, _, _ in candidates.working}
    owners = {ref for ref, t, *_ in candidates.technical if task == t}
    choices = []
    for r in records:
        if not r.selection:
            choices.extend((1, f.stamp[2], (f.path,), r.producer)
                           for f in r.files if f.path in working)
        elif r.selection in owners:
            priority = {"temporary": 0, "cache": 2, "costly": 3}[r.selection.output]
            size = sum(f.stamp[2] for f in r.files)
            if priority < 3 or costly:
                choices.append((priority, size, tuple(f.path for f in r.files), r.selection))
    disk = next((v["shortfall"] for v in (space or Space()).preview(demand or {})
                 if v["device"] == str(Path(owner).stat().st_dev)), 0)
    occupied = usage(r for r in records if r.task == task and r.selection and r.selection.output in ("cache", "costly"))
    cache = cache_shortfall(occupied.verified_bytes, _count(growth), _count(high), low) if high is not None else 0
    selected, refs = [], []
    for rank in range(4):
        needed = max(disk, cache if rank >= 2 else 0)
        if needed <= 0:
            continue
        ordered = sorted((c for c in choices if c[0] == rank),
                         key=lambda c: (c[1] < needed, c[1] if c[1] >= needed else -c[1], c[2]))
        for _, size, files, ref in ordered:
            if disk <= 0 and (rank < 2 or cache <= 0):
                break
            selected.extend(files)
            refs.append(ref)
            disk -= size
            if rank >= 2:
                cache -= size
    return preview_release(owner, refs, selected, methods=methods) if selected else None


def preview_purge(owner, operation_id, *, devices=None, methods=()):
    return _exit(owner, "purge", None, devices, previous=operation_id, methods=tuple(sorted(set(methods))))


def preview_reinstate(owner, operation_id):
    return _exit(owner, "reinstate", None, None, previous=operation_id)


def _parent(path):
    s = path.stat()
    return s.st_dev, s.st_ino


def _quarantined(owner, authority, previous, action, reasons):
    entry = operation_status(owner, previous)
    if (not entry or entry["action"] != "quarantine" or entry["state"] not in ("completed", "failed")
            or entry["scope"]["owner"] != authority):
        raise ValueError("Require a confirmed quarantine")
    old = entry["scope"]
    destination = DataRoot.open(old["root"][1])
    if (destination.id, str(destination.path), *_parent(destination.path)) != old["root"]:
        raise ValueError("Quarantine root changed")
    targets = {}
    for folder in set(old["producers"].values()) | {str(owner)}:
        targets.update(isolated(Path(folder), previous))
    kept = [m for m in old["members"] if targets.get(Path(m[1]))]
    if not kept:
        raise ValueError("No confirmed quarantine members remain")
    if action == "purge" and (entry["result"].get("confirmed") != len(old["members"])
                              or len(targets) != len(old["members"])):
        reasons.append("Incomplete quarantine. Reinstate confirmed members first")
    if old["publication"] and action == "reinstate" and None in targets.values():
        reasons.append("Partly purged archive requires independent recovery")
    area = destination.location("quarantine", previous)
    for _, name, stamp, parent, _ in kept:
        p = Path(name)
        q = area/p.relative_to(destination.path)
        if targets[p] != q or q.resolve() != q or file_info(q) != (list(stamp), 1):
            raise ValueError("Quarantine identity changed")
        if p.exists() or p.is_symlink() or p.resolve() != p or _parent(p.parent) != parent:
            reasons.append("Original position has changed or is no longer vacant")
    return destination, old, tuple(reversed(kept))


def _exit(owner, action, destination, devices, *, items=(), paths=(), required=(), methods=(),
          publication=None, producers=None, previous=None, operation=None, alternative=None):
    owner = Path(owner).resolve(strict=True)
    authority = batch_id(owner, require_owner=True)
    operation = operation or uuid4().hex
    reasons, groups, prior, manifest = [], {}, {}, None
    archive = retained = None
    if previous:
        if action not in ("purge", "reinstate"):
            raise ValueError("Invalid follow-up to quarantine")
        destination, old, kept = _quarantined(owner, authority, previous, action, reasons)
        publication, producers = old["publication"], old["producers"]
        alternative = old["alternative"]
        required = old["required"]
        items = tuple(i if isinstance(i, str) else Reference(*i) for i in old["selected"])
        prior = {Path(m[1]): m[2] for m in kept}
        paths = tuple(prior)
    elif (action == "reinstate" or publication and action != "quarantine"
          or not publication and (action == "quarantine") != (destination is not None)):
        raise ValueError("Disposition does not match the required destination")
    if publication:
        destination, base, archive, stamp, batches, held = published_archive(owner, publication, quarantine=previous)
        manifest = base/"archive.json"
        if held and action != "reinstate":
            reasons.append("Archive held for review")
        inline = {encode(v) for v in archive.items.values() if "value" in v}
        if inline and action != "reinstate":
            if alternative and alternative != publication:
                place, path, other, proof, _, _ = published_archive(owner, alternative)
                inline.difference_update(encode(v) for v in other.items.values() if "value" in v)
                retained = place.id, str(place.path), str(path/"archive.json"), proof
            if inline:
                reasons.append("Require independent evidence for all inline items")
        if set(producers) != set(batches):
            raise ValueError("Require all publishing authorities")
        check_tree(archive.folder, ("archive.json", *archive.files))
        if not previous:
            paths = (manifest, *(base/n for n in archive.files))
        elif action == "reinstate" and not reasons:
            check_tree(base, ("archive.json", *archive.files))
            for _, name, saved, _, _ in old["members"]:
                if Path(name) not in prior and file_info(Path(name)) != (list(saved), 1):
                    reasons.append("Changed archive member outside quarantine")
        for batch, root in sorted(producers.items()):
            refs = tuple(Reference(*v["origin"]) for v in archive.items.values()
                         if "files" in v and v["origin"][0] == batch)
            groups[batch] = (Path(root).resolve(strict=True), refs,
                             tuple(p for p in paths if p.is_relative_to(base/"data"/batch)))
    else:
        groups[authority] = (owner, items, paths)
    if not paths:
        raise ValueError("Empty disposition")
    if action == "purge" and not previous:
        reasons.append("Require verified quarantine evidence")
    roots, evidence, reports = {}, {}, []
    for batch, (root, refs, selected) in groups.items():
        if batch_id(root, require_owner=True) != batch:
            raise ValueError("Different producer")
        roots[batch] = str(root)
        review = preview(root, refs, remove=selected, devices=devices, required=required, methods=methods,
                         _whole=(destination, archive.version) if archive else None, _prior=prior)
        reports.append(review)
        if action != "reinstate":
            reasons.extend(review.blockers)
        if action == "release" and not review.technical_only:
            reasons.append("Direct release requires proven technical outputs")
        removed = set(selected)
        for record in (*review.records, *(r for _, r in review.replicas)):
            for f in record.files:
                if f.path in removed and f.status == "verified":
                    trial = f.path.parent.name if f.product and f.path.parent.parent in (root/"results", root/"work") else None
                    evidence[f.path] = batch, f.stamp, trial
                    if action != "reinstate" and any(p.reason == "lock" for p in f.protections):
                        reasons.append("Quarantine held for review")
        if archive:
            registered = {place.manifest for place, _ in review.replicas if isinstance(place, ArchiveLocation)
                          and place.version == archive.version and place.root == destination}
            if registered != {stamp}:
                reasons.append("Archive not registered at every producer")
    if manifest:
        evidence[manifest] = authority, stamp, None
    changes = tuple(paths)
    marker = None
    if destination:
        marker = destination.id, str(destination.path), *_parent(destination.path)
        target = destination.location("quarantine", previous or operation)
        if (not previous and target.exists() or
                not all(p.is_relative_to(destination.path) and not p.is_relative_to(destination.path/"quarantine")
                        for p in paths)):
            reasons.append("Require a vacant quarantine in the same managed root")
        else:
            changes += tuple(target/p.relative_to(destination.path) for p in paths)
    if set(paths) != evidence.keys():
        reasons.append("Unverified disposition members")
    members = [(evidence[p][0], str(p), evidence[p][1], _parent(p.parent), evidence[p][2])
               for p in paths if p in evidence]
    if previous and tuple(members) != kept:
        reasons.append("Quarantined members no longer match the original decision")
    scope = snapshot(dict(owner=authority, action=action, selected=items, methods=methods, required=required,
                          producers=roots, publication=publication, previous=previous, root=marker,
                          alternative=alternative, retained=retained,
                          facts=_key([_impact(r) for r in reports]), members=members, bytes=0,
                          affected_bytes=sum(m[2][2] for m in members)))
    return Plan(operation, action, owner, scope, tuple(reports) if archive else reports[0], destination,
                changes, (), tuple(dict.fromkeys(reasons)))


def _refresh(plan, space, devices):
    r = plan.review
    scope = plan.scope
    scratch = dict(scope.get("scratch", ()))
    if "members" in scope:
        selected = tuple(i if isinstance(i, str) else Reference(*i) for i in scope["selected"])
        fresh = _exit(plan.owner, plan.action, plan.destination, devices, items=selected,
                      paths=tuple(Path(m[1]) for m in scope["members"]), required=scope["required"],
                      methods=scope["methods"], publication=scope["publication"], producers=scope["producers"],
                      previous=scope["previous"], alternative=scope["alternative"], operation=plan.id)
    elif "resume" in plan.scope:
        fresh = preview_resume(plan.owner, plan.scope["resume"], space=space)
    elif isinstance(r, Selection):
        fresh = _creation(plan.owner, r.refresh(), plan.destination, plan.action, scratch, space, {})
    elif isinstance(r, Check):
        fresh = preview_verify(plan.owner, r.archive.folder, purpose=r.purpose, expected=r.archive.version)
    else:
        raise ValueError("Unknown plan")
    if fresh.scope != plan.scope or fresh.action != plan.action or set(fresh.changes) != set(plan.changes):
        raise ValueError("Operation scope changed")
    if fresh.blockers:
        raise ValueError(f"Blocked operation: {fresh.blockers}")
    return replace(fresh, id=plan.id)


@dataclass(frozen=True, slots=True)
class Approval:
    """Resolved by the trusted initiating session, never loaded from an archive or supplied as a flag."""
    basis: str
    scopes: tuple[str, ...]
    operation: str | None = None
    task: str | None = None
    expires: float | None = None
    limit: int | None = None
    policy: str | None = None
    production: tuple = ()


class _Stopped(PermissionError):
    pass


def _authorize(plan, lookup, task, *, initial=False):
    decision = lookup(plan.key)
    if (not isinstance(decision, Approval) or not isinstance(decision.basis, str) or not decision.basis.strip()
            or not isinstance(decision.scopes, tuple) or not decision.production and plan.key not in decision.scopes
            or decision.expires is not None and (not isfinite(decision.expires) or not time() < decision.expires)
            or decision.limit is not None and plan.scope.get("affected_bytes", plan.scope["bytes"]) > _count(decision.limit)):
        raise _Stopped("Missing, withdrawn, expired or exceeded approval")
    if initial and decision.production:
        # A future output must come from the authorized owner, task, role and method revision.
        if decision.operation or decision.scopes or plan.action != "release":
            raise _Stopped("Outside authorized production")
        review = plan.review
        actual = {(r.batch, t, r.output, method) for r, t, method, _ in review.technical}
        working = {p for p, _, _ in review.working}
        # Existing native work belongs to its recorded batch, not a task supplied at disposal time.
        actual.update((r.batch, r.batch, "working", r.method) for r in review.records
                      if not r.selection and any(f.path in working for f in r.files))
        if not actual or not actual.issubset(decision.production):
            raise _Stopped("Outside authorized production")
    if decision.operation is not None:
        if decision.operation != plan.id or decision.scopes != (plan.key,) or decision.task is not None:
            raise _Stopped("Single approval belongs to another operation")
    else:
        if decision.task is not None:
            if not task or task != decision.task:
                raise _Stopped("Outside active task")
        elif decision.expires is None:
            raise _Stopped("Require a finite policy")
        if plan.action not in ("archive", "verify") and not (decision.task and plan.action == "restore"):
            if (plan.action != "release" or not isinstance(decision.policy, str) or not decision.policy.strip()
                    or decision.limit is None):
                raise _Stopped("Outside bounded policy")
    return snapshot(dict(basis=decision.basis, operation=decision.operation, task=decision.task,
                         expires=decision.expires, limit=decision.limit, policy=decision.policy,
                         production=decision.production))


def _advance(root, entry, state, *, error=None, **facts):
    result = dict(entry["result"])
    if result.keys() & facts.keys():
        raise ValueError("Do not overwrite a confirmed fact")
    updated = snapshot(dict(entry, state=state, error=error, result={**result, **facts}))
    save_operation(root, updated, previous=entry if entry["state"] else None)
    return updated


def _marker(lock, value=b""):
    lock.truncate(1)
    if value:
        lock.write(value)
    lock.flush()
    os.fsync(lock.fileno())


def _ticket(owner, ident):
    return encode((str(owner), ident)).encode()


class _Operation:
    """Only execution code can record an effect. A duplicate has no right to enter a step."""

    def __init__(self, plan, entry, lookup, task, devices):
        self.plan, self.entry, self.lookup, self.task = plan, entry, lookup, task
        self.devices = devices

    def before_step(self):
        if self.entry["state"] != "running":
            raise RuntimeError("Inactive operation")
        if _authorize(self.plan, self.lookup, self.task) != self.entry["authorization"]:
            raise _Stopped("Changed decision")

    def confirm(self, **facts):
        if self.entry["state"] != "running":
            raise RuntimeError("Inactive operation")
        self.entry = _advance(self.plan.owner, self.entry, "running", **facts)


def _existing(plan):
    entry = operation_status(plan.owner, plan.id)
    if entry and (entry["action"] != plan.action or entry["scope"] != plan.scope):
        raise ValueError("Operation ID reused for another scope")
    return entry


@contextmanager
def _operation(plan, lookup, *, task=None, space=None, devices=None):
    """One maintenance writer. No SQLite transaction spans a payload read or a callback."""
    if UUID(hex=plan.id).hex != plan.id:
        raise ValueError("Invalid operation identity")
    if existing := _existing(plan):
        yield None, existing
        return
    if plan.blockers:
        raise ValueError(f"Blocked operation: {plan.blockers}")
    with _exclusive("maintenance.owner") as lock:
        if existing := _existing(plan):
            yield None, existing
            return
        if previous := lock.read():
            raise RuntimeError(f"Reconcile interrupted operation {previous.decode()}")
        fresh = _refresh(plan, space, devices)
        approval = _authorize(fresh, lookup, task, initial=True)
        if approval["policy"]:
            if approval["operation"] or fresh.action != "release":
                raise _Stopped("A cumulative policy is for technical releases only")
            check_budget(fresh.owner, approval["policy"], approval["limit"], fresh.scope["affected_bytes"])
        entry = dict(id=plan.id, action=plan.action, scope=plan.scope, authorization=approval,
                     state=None, result={}, error=None)
        pending = _advance(plan.owner, entry, "pending")
        _marker(lock, _ticket(plan.owner, plan.id))
        running = _advance(plan.owner, pending, "running")
        op = _Operation(fresh, running, lookup, task, devices)
        try:
            yield op, None
            if not op.entry["result"] or (plan.action in ("archive", "migrate", "restore", "register", "resume")
                                           and "registered" not in op.entry["result"]):
                raise RuntimeError("Missing operation evidence")
        except _Stopped as exc:
            op.entry = _advance(plan.owner, op.entry, "failed", error=str(exc))
            raise
        except BaseException as exc:
            op.entry = _advance(plan.owner, op.entry, "unknown", error=type(exc).__name__)
            raise
        else:
            op.entry = _advance(plan.owner, op.entry, "completed")
        finally:
            if op.entry["state"] in ("completed", "failed"):
                _marker(lock)


def reconcile(owner, ident, *, stopped_by):
    """Close a stopped writer after independent review. Never certify missing effects or retry it."""
    owner = Path(owner).resolve(strict=True)
    if not isinstance(stopped_by, str) or not stopped_by.strip():
        raise ValueError("Specify the evidence for confirmed cessation")
    with _exclusive("maintenance.owner") as lock:
        marker = lock.read()
        entry = operation_status(owner, ident)
        if (not entry or marker and marker != _ticket(owner, ident)
                or not marker and entry["state"] != "pending"):
            raise ValueError("No matching interrupted owner")
        token = "maintenance/" + ident
        if token in Space.progress():
            Space().reconcile(token, evidence=stopped_by, stopped=True)
        if entry["state"] in ("running", "unknown") and "members" in entry["scope"]:
            entry = _inspect_step(owner, entry)
        if entry["state"] not in ("completed", "failed"):
            entry = _advance(owner, entry, "failed", error=entry["error"] or "Interrupted", stopped_by=stopped_by)
        _marker(lock)
        return entry


def create_archive(plan, lookup, *, task=None, space=None, progress=None):
    """Create once. A repeated operation returns its receipt, never starts recovery."""
    if plan.action not in ("archive", "migrate"):
        raise ValueError("Require a new archive plan")
    return _write(plan, lookup, task, space, progress)


def restore(plan, lookup, *, task=None, space=None, progress=None):
    """Publish only the selected material, without admitting it to a study or launching software."""
    if plan.action != "restore":
        raise ValueError("Require a restoration plan")
    return _write(plan, lookup, task, space, progress)


def open_restore(owner, ident, purpose=None):
    """Reuse the independent target read only at the same location and unchanged file identities."""
    entry = operation_status(owner, ident)
    if (not entry or entry["state"] != "completed" or "restored" not in entry["result"]
            or entry["scope"]["owner"] != batch_id(owner, require_owner=True)):
        raise ValueError("Require a completed recovery")
    receipt = entry["result"]
    check = check_archive(receipt["folder"], purpose, expected=receipt["published"])
    stamps = receipt["restored"]
    return replace(check, members=tuple(Member(m.path, "verified", m.stamp)
                                        if m.stamp and m.stamp == stamps[m.path] else m for m in check.members))


def resume_archive(plan, lookup, *, task=None, space=None, progress=None):
    """Only an explicitly previewed, newly authorized continuation can use prior checkpoints."""
    if plan.action not in ("resume", "register") or "resume" not in plan.scope:
        raise ValueError("Require a continuation plan")
    return _write(plan, lookup, task, space, progress)


def _write(plan, lookup, task, space, progress):
    space = space or Space()
    with _operation(plan, lookup, task=task, space=space) as (op, previous), ExitStack() as reservations:
        if previous:
            return previous
        plan = op.plan
        job = plan.scope.get("job", plan.id)
        saved = checkpoints(plan.owner, job) if job != plan.id else {}

        def remember(name, value):
            checkpoint(plan.owner, job, name, value)
            saved[name] = value

        def report(phase, member=None, size=0):
            if progress:
                progress(snapshot(dict(phase=phase, member=member, bytes=size)))

        op.before_step()
        volume = plan.owner if plan.action == "register" else plan.destination.path
        written = reservations.enter_context(space.transfer(
            "maintenance/"+plan.id, dict(plan.scope["allocation"]), volume, plan.scope["storage_bytes"]))
        if not saved:
            remember("recipe", plan.review.recipe())
        roots = saved["recipe"]["roots"]
        op.confirm(archive_job=job, producers=sorted(roots))
        if plan.action == "register":
            archive = plan.review.archive
        else:
            archive = _publish(op, written, job, saved, remember, report)
        if "published" not in saved:
            remember("published", archive.version)
        # Ordinary producers keep the manifest stamp in their registrations. Inline-only archives have none.
        extra = {"manifest": saved["ready"][1]} if not roots and not archive.origins else {}
        op.confirm(published=archive.version, folder=str(archive.folder), **extra)
        report("published")
        for batch, root in sorted(roots.items()):
            if "registered/"+batch in saved:
                continue
            op.before_step()
            register_archive(Path(root), batch, plan.destination, archive, saved)
            remember("registered/"+batch, True)
            op.confirm(**{"registered/"+batch: True})
            report("registered", batch)
        if archive.origins:
            op.before_step()
            confirm_folder(archive.folder, archive.folder.stat().st_dev, saved)
            op.confirm(restored={n: saved["verified/"+n] for n in archive.files},
                       anchored=sorted(k for k, v in saved["recipe"]["restore"].items() if v["anchored"]))
        op.confirm(registered=sorted(roots))
    return op.entry


def _publish(op, written, job, saved, remember, report):
    plan = op.plan
    selection = plan.review
    unit = plan.scope["unit"]
    with ExitStack() as readers:
        if os.name == "nt" and selection.files:
            protect_inputs(readers, (f.path for f in selection.files.values()))
        stage, inode = staging(plan.destination, job, saved)
        if "stage" not in saved:
            remember("stage", inode)
        total = 0

        def copying(size):
            boundary = size == file.stamp[2] or size % (64*1024*1024) == 0
            written(total+size, check=boundary)
            if boundary:
                op.before_step()
            report("copying", name, size)

        for name, file in selection.files.items():
            if name not in saved:
                op.before_step()
                copied = copy_member(stage, name, file, plan.id, selection.expected.get(name), copying)
                remember(name, copied)
                total += (file.stamp[2]+unit-1)//unit*unit
                report("copied", name, file.stamp[2])
            if "verified/"+name not in saved:
                op.before_step()
                remember("verified/"+name, verify_member(stage, name, saved[name]))
                report("verified", name, file.stamp[2])
        op.before_step()
        if "ready" not in saved:
            remember("ready", prepare_manifest(stage, selection, saved, plan.id))
            total = plan.scope["storage_bytes"]
        op.confirm(prepared=saved["ready"][0], verified_bytes=selection.payload_bytes)
        report("prepared")
        op.before_step()
        written(total)
        if _key(_selection_facts(selection.refresh())) != plan.scope["facts"]:
            raise ValueError("Source or protection changed before publication")
        stamp = plan.destination.path.stat()
        if (stamp.st_dev, stamp.st_ino) != plan.scope["destination"][2:]:
            raise ValueError("Destination changed before publication")
        return publish_archive(stage, plan.destination, saved)


def verify_archive(plan, lookup, *, task=None, progress=None):
    """A single explicitly approved deep comparison. Return its receipt even on duplicate submission."""
    if plan.action != "verify":
        raise ValueError("Require a verification plan")
    with _operation(plan, lookup, task=task) as (op, previous):
        if previous:
            return previous
        check = op.plan.review
        verified = []

        def observed(member):
            if member.status == "verified":
                verified.append(member.path)
            if progress:
                progress(member)

        try:
            report = check_archive(check.archive.folder, check.purpose, expected=check.archive.version,
                                   deep=True, before=op.before_step, progress=observed)
            after = check_archive(check.archive.folder, check.purpose, expected=check.archive.version)
            if (after.members != check.members
                    or any(m.stamp != initial.stamp for m, initial in zip(report.members, check.members, strict=True))):
                raise ValueError("Approved member changed during verification")
        except BaseException:
            if verified:
                op.confirm(checked_before_stop=verified)
            raise
        op.confirm(version=check.archive.version, purpose=check.purpose, content=report.content,
                   verified_bytes=report.verified_bytes,
                   exceptions=[(m.path, m.status) for m in report.members if m.status != "verified"])
    return op.entry


def release(plan, lookup, *, task=None, devices=None, progress=None):
    """Remove qualified technical content only."""
    return _dispose("release", plan, lookup, devices, progress, task)


def quarantine(plan, lookup, *, devices=None, progress=None):
    return _dispose("quarantine", plan, lookup, devices, progress)


def reinstate(plan, lookup, *, progress=None):
    return _dispose("reinstate", plan, lookup, None, progress)


def purge(plan, lookup, *, devices=None, progress=None):
    return _dispose("purge", plan, lookup, devices, progress)


def _support(plan):
    """Guard actual alternatives, working-copy sources and technical rebuild inputs."""
    support = {}
    locations = {plan.destination} if plan.destination else set()
    if plan.scope["retained"]:
        ident, root, path, stamp = plan.scope["retained"]
        locations.add(DataRoot(ident, Path(root)))
        support[Path(path)] = stamp
    if plan.action == "reinstate":
        return support, locations
    for r in plan.review if isinstance(plan.review, tuple) else (plan.review,):
        removed = set(r.selected)
        support.update((p, stamp) for _, p, stamp in r.working)
        for _, _, _, inputs in r.technical:
            support.update(inputs)
        for record in r.records:
            if record.selection and all(f.status == "verified" and f.path not in removed for f in record.files):
                support.update((f.path, f.stamp) for f in record.files)
        for location, record in r.replicas:
            if all(f.status == "verified" and f.path not in removed for f in record.files):
                support.update((f.path, f.stamp) for f in record.files)
                if isinstance(location, ArchiveLocation):
                    support[location.path.parent/"archive.json"] = location.manifest
                    location = location.root
                locations.add(location)
    return support, locations


def _dispose(action, plan, lookup, devices, progress, task=None):
    if action != plan.action or "members" not in plan.scope:
        raise ValueError("Disposition must match the preview")
    if os.name != "nt":
        raise OSError("Disposition requires local NTFS")
    with _operation(plan, lookup, task=task, devices=devices) as (op, previous):
        if previous:
            return previous
        plan, scope = op.plan, op.plan.scope
        roots = {k: Path(v) for k, v in scope["producers"].items()}
        roots[scope["owner"]] = plan.owner
        members = scope["members"]
        folders = {Path(item[1]).parent for item in members}
        start = volume_free(folders)
        totals = dict(confirmed=0, removed=0, moved=0, free_before=start)
        with watch(roots.values(), plan.owner) as writing, safeguard(*_support(plan)):
            _refresh(plan, None, devices)
            for i, item in enumerate(members):
                batch, name, stamp, parent, _ = item
                original = Path(name)
                other = plan.changes[len(members)+i] if plan.destination else None
                source = other if scope["previous"] else original
                target = original if action == "reinstate" else other if action == "quarantine" else None
                with ExitStack() as held:
                    handle, allocation = held.enter_context(member(source, stamp, target, original, parent,
                                                                   make=action == "quarantine"))
                    if action == "reinstate" and scope["publication"] and i == len(members)-1:
                        # Only a complete, unchanged tree can become a published archive again.
                        old = operation_status(plan.owner, scope["previous"])["scope"]["members"]
                        restored = {Path(p): s for _, p, s, _, _ in old[1:]}
                        held.enter_context(safeguard(restored))
                        check_tree(original.parent, [p.relative_to(original.parent).as_posix() for p in restored])
                    op.before_step()
                    with writing() as databases:
                        change(handle, target)
                        held.close()
                        if source.exists() or target and file_info(target) != (list(stamp), 1):
                            raise RuntimeError("Unconfirmed file operation")
                        totals["confirmed"] += 1
                        totals["moved" if target else "removed"] += allocation
                        confirm(databases, plan.owner, roots[batch], plan.id, action, item, other, totals)
                    op.entry = dict(op.entry, result=snapshot(totals))
                if progress:
                    progress(snapshot(dict(phase=action, member=name, count=i+1, total=len(members),
                                           allocation=allocation)))
        end = volume_free(folders)
        op.confirm(free_after=end, free_change={d: end[d]-v for d, v in start.items()})
    return op.entry


def _inspect_step(owner, entry):
    """Only one member can be between the OS effect and acknowledgement. Never infer deletion."""
    scope = entry["scope"]
    i = entry["result"].get("confirmed", 0)
    if i == len(scope["members"]):
        return entry
    item = scope["members"][i]
    batch, name, stamp, parent, _ = item
    source, target, other = Path(name), None, None
    if scope["root"]:
        root = DataRoot.open(scope["root"][1])
        if (root.id, str(root.path), *_parent(root.path)) != scope["root"] or _parent(source.parent) != parent:
            raise ValueError("Changed root during recovery")
        other = root.location("quarantine", scope["previous"] or entry["id"])/source.relative_to(root.path)
        if scope["previous"]:
            source, target = other, source if entry["action"] == "reinstate" else None
        else:
            target = other
    if source.exists():
        state = "unchanged" if file_info(source) == (list(stamp), 1) and not (
            target and target.exists()) else "conflict"
        return _advance(owner, entry, "unknown", inspection=state)
    producer = Path(scope["producers"].get(batch, owner))
    if batch_id(producer, require_owner=True) != batch:
        raise ValueError("Producer changed during recovery")
    moved = target and target.is_file() and target.resolve() == target and file_info(target) == (list(stamp), 1)
    if moved:
        facts = snapshot(dict(entry["result"], confirmed=i+1, inspection="verified move", allocation_unknown=True))
    elif scope["previous"]:
        # A missing isolated file is already unconfirmed at the producer. Never sign a purge here.
        return _advance(owner, entry, "unknown", inspection="unconfirmed")
    else:
        facts = snapshot(dict(entry["result"], inspection="unconfirmed"))
    with safeguard({target: stamp} if moved else {}), watch([owner, producer], owner) as writing, writing() as dbs:
        confirm(dbs, owner, producer, entry["id"], entry["action"] if moved else "unconfirmed",
                item, other if moved else None, facts, inspecting=True)
    return dict(entry, result=facts)
