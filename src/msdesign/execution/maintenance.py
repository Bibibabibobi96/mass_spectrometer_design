"""Bounded maintenance decisions and recovery. No scientific, solver or GUI dependencies."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
from time import time
from typing import Mapping
from uuid import UUID, uuid4

from ..store.archives import Check, Member, RestoreSource, Selection, check_archive, recovery, reselect
from ..store.index import batch_id, encode, operation_status, save_operation, snapshot
from ..store.locations import DataRoot
from ..store.publishing import (checkpoint, checkpoints, confirm_folder, copy_member, index_allowances, prepare_manifest,
                                publish_archive, register_archive, staging, verify_member)
from ..store.results import Reference
from ..store.retention import Preview, preview
from .ownership import _exclusive, protect_inputs
from .resources import _count
from .space import Space, allocation_unit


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
    return _key((producers, files, holds, sorted((str(p), str(s), stamp) for p, s, stamp in review.working)))


@dataclass(frozen=True, slots=True)
class Plan:
    id: str
    action: str
    owner: Path
    scope: Mapping
    review: Selection | Check | Preview
    destination: DataRoot | None
    changes: tuple[Path, ...]
    volumes: tuple
    blockers: tuple[str, ...]

    @property
    def key(self):
        return _key(self.scope)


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
    else:
        scope["paths"] = sorted(map(str, review.selected))
        removed = set(review.selected)
        sizes = {f.path: f.stamp[2] for r in (*review.records, *(r for _, r in review.replicas))
                 for f in r.files if f.path in removed}
        scope["affected_bytes"] = sum(sizes.values()) if sizes.keys() == removed else None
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


def preview_release(owner, items, paths, *, action="release", required=(), devices=None, destination=None):
    """Check exact paths at their authority. No wildcard, auto-expansion or future space credit."""
    if (action not in ("release", "quarantine", "purge") or not paths
            or (action == "quarantine") != (destination is not None)):
        raise ValueError("Specify disposition and exact paths")
    if isinstance(items, (str, Reference)):
        raise TypeError("List individual results")
    items = tuple(sorted(set(items), key=encode))
    report = preview(owner, items, remove=paths, required=required, devices=devices)
    if not report.selected:
        raise ValueError("Empty disposition")
    return _disposition(owner, action, items, report, destination, uuid4().hex)


def _disposition(owner, action, items, report, destination, operation):
    reasons, target, changes = list(report.blockers), None, report.selected
    if action == "quarantine":
        target = destination.location("quarantine", operation)
        root = destination.path
        if not all(p.is_relative_to(root) and not p.is_relative_to(root/"quarantine") for p in changes):
            reasons.append("Quarantine requires the same managed root")
        else:
            changes += tuple(target/p.relative_to(root) for p in changes)
    if action == "purge":
        reasons.append("Require verified quarantine evidence")
    return _plan(owner, action, report, items, (_impact(report), sorted(map(str, report.required))),
                 changes=changes, blockers=reasons, operation=operation, destination=destination, target=target)


def _refresh(plan, space, devices):
    r = plan.review
    scratch = dict(plan.scope["scratch"])
    if "resume" in plan.scope:
        fresh = preview_resume(plan.owner, plan.scope["resume"], space=space)
    elif isinstance(r, Selection):
        fresh = _creation(plan.owner, r.refresh(), plan.destination, plan.action, scratch, space, {})
    elif isinstance(r, Check):
        fresh = preview_verify(plan.owner, r.archive.folder, purpose=r.purpose, expected=r.archive.version)
    else:
        selected = [v if isinstance(v, str) else Reference(*v) for v in plan.scope["selected"]]
        report = preview(plan.owner, selected, remove=r.selected, required=r.required, devices=devices)
        fresh = _disposition(plan.owner, plan.action, selected, report, plan.destination, plan.id)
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


def _technical(review):
    if not isinstance(review, Preview):
        return False
    if set(review.selected) == {p for p, _, _ in review.working}:
        return True
    selected = set(review.selected)
    confirmed = set()
    for record in (*review.records, *(r for _, r in review.replicas)):
        for f in record.files:
            if f.path not in selected:
                continue
            if (f.product and f.copy or not any(p.result == record.selection for p in f.protections)
                    or any(p.policy != "cache" or p.pinned for p in f.protections)):
                return False
            confirmed.add(f.path)
    return confirmed == selected and all(i.after.online for i in review.impacts)


class _Stopped(PermissionError):
    pass


def _authorize(plan, lookup, task):
    decision = lookup(plan.key)
    if (not isinstance(decision, Approval) or not isinstance(decision.basis, str) or not decision.basis.strip()
            or not isinstance(decision.scopes, tuple) or plan.key not in decision.scopes
            or decision.expires is not None and (not isfinite(decision.expires) or not time() < decision.expires)
            or decision.limit is not None and plan.scope.get("affected_bytes", plan.scope["bytes"]) > _count(decision.limit)):
        raise _Stopped("Missing, withdrawn, expired or exceeded approval")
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
            if not _technical(plan.review):
                raise _Stopped("Outside bounded policy")
    return snapshot(dict(basis=decision.basis, operation=decision.operation, task=decision.task,
                         expires=decision.expires, limit=decision.limit))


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
        if isinstance(self.plan.review, Preview):
            _refresh(self.plan, None, self.devices)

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
        approval = _authorize(fresh, lookup, task)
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
        op.confirm(published=archive.version, folder=str(archive.folder))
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
