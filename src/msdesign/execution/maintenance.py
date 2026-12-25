"""Bounded maintenance decisions and recovery. No scientific, solver or GUI dependencies."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
from time import time
from typing import Mapping
from uuid import uuid4

from ..store.archives import Check, Selection, check_archive
from ..store.index import batch_id, encode, operation_status, save_operation, snapshot
from ..store.locations import DataRoot
from ..store.results import Reference
from ..store.retention import Preview, preview
from .ownership import _exclusive
from .resources import _count
from .space import Space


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
          changes=(), scratch=None, space=None, blockers=(), operation=None):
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
        if amount:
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
    volumes = (space or Space()).preview(amounts) if amounts else ()
    if any(v["exclusive"] or v["pressure"] or v["shortfall"] or v["budget_shortfall"] for v in volumes):
        reasons.append("Insufficient headroom or conflicting reservation")
    scope["bytes"] = sum(amounts.values())
    return Plan(operation or uuid4().hex, action, owner, snapshot(scope), review, destination, tuple(changes),
                snapshot(volumes), tuple(dict.fromkeys(reasons)))


def preview_archive(owner, selection, destination, *, migrate=False, scratch=None, space=None):
    """Migration starts with an independent archive. Source retirement requires a separate decision."""
    target = destination.location("archives", selection.id)
    changes = (target/"archive.json", *(target/n for n in selection.files))
    facts = (selection.id, selection.created_at, selection.items, selection.uses,
             sorted(_impact(r) for r in selection.reviews))
    return _plan(owner, "migrate" if migrate else "archive", selection, selection.selected, facts,
                 destination=destination, target=target, changes=changes, scratch=scratch, space=space,
                 amount=selection.payload_bytes+selection.description_bytes)


def _from_archive(owner, check, destination, scratch, space, operation):
    a = check.archive
    missing = [f"{m.status}: {m.path}" for m in check.members if not m.stamp or m.status == "conflict"]
    target = destination.location("studies", operation) if destination else None
    selected = check.requirements["requires"] if check.purpose else tuple(a.items)
    files = tuple(m.path for m in check.members)
    return _plan(owner, "restore" if target else "verify", check, selected,
                 (str(a.folder), a.version, check.purpose, check.members), operation=operation,
                 destination=destination, target=target, scratch=scratch, space=space, blockers=missing,
                 changes=(target/"source.json", *(target/n for n in files)) if target else (),
                 amount=len(a.provenance(check.purpose)) + sum(a.files[n]["size"] for n in files) if target else 0)


def preview_restore(owner, folder, destination, *, purpose, expected=None, scratch=None, space=None):
    """Materialize selected bytes in a new workspace, never revive the source index."""
    return _from_archive(owner, check_archive(folder, purpose, expected=expected), destination, scratch, space,
                         uuid4().hex)


def preview_verify(owner, folder, *, purpose=None, expected=None):
    return _from_archive(owner, check_archive(folder, purpose, expected=expected), None, None, None, uuid4().hex)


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
    if isinstance(r, Selection):
        fresh = preview_archive(plan.owner, r.refresh(), plan.destination, migrate=plan.action == "migrate",
                                space=space, scratch=scratch)
    elif isinstance(r, Check):
        check = check_archive(r.archive.folder, r.purpose, expected=r.archive.version)
        fresh = _from_archive(plan.owner, check, plan.destination, scratch, space, plan.id)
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
            if not op.entry["result"]:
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
        if entry["state"] not in ("completed", "failed"):
            entry = _advance(owner, entry, "failed", error=entry["error"] or "Interrupted", stopped_by=stopped_by)
        _marker(lock)
        return entry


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
