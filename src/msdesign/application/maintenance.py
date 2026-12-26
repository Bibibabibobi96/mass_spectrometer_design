"""Explicit preservation and reversible withdrawal of registered desktop job results."""

from pathlib import Path

from ..execution.maintenance import (Approval, create_archive, preview_archive, preview_reinstate,
                                     preview_release, preview_restore, preview_verify, quarantine,
                                     reinstate, restore, verify_archive)
from ..execution.space import Space
from ..store.archives import Use, inspect_archive, select
from ..store.index import batch_id, has_index
from ..store.locations import DataRoot
from ..store.results import Reference, inventory
from ..store.retention import preview


def ensure_root(path):
    """Open a managed workspace or initialize an explicitly selected empty directory."""
    try:
        return DataRoot.open(path)
    except FileNotFoundError:
        return DataRoot.create(path)


def recovery_owner(root):
    """Explicitly initialize a local receipt owner for archives from another machine."""
    data = ensure_root(root)
    owner = data.location("studies", "archive-recovery")
    return owner if has_index(owner) else data.new_study(owner.name)


def owners(root):
    """Locate possible authorities. An index alone never establishes a usable result."""
    data = DataRoot.open(root)
    for job in sorted((data.path/"jobs").glob("*")):
        if job.resolve() != job or not has_index(job):
            continue
        yield job.name + "   /   Report and inputs", job
        native = job/"native"
        if native.resolve() == native and has_index(native):
            yield job.name + "   /   Native products", native
    owner = data.location("studies", "archive-recovery")
    if has_index(owner):
        yield "Archive recovery", owner


def capacity(path):
    return Space().preview({Path(path): 0})


def job_inventory(owner):
    """Use the report's recorded direct sources even when the report is quarantined."""
    native = owner.name == "native"
    job = owner.parent if native else owner
    ref = Reference(batch_id(job, require_owner=True), "report", "desktop")
    refs = (ref,)
    if native:
        report, = inventory(job, [ref])
        batch = batch_id(owner, require_owner=True)
        refs = tuple(s for s in report.sources if s.batch == batch)
        if not refs:
            raise ValueError("No native products registered for this report")
    state = preview(owner, refs)
    return tuple(r for r in state.records if r.selection in refs), state


def plan_for(action, owner, *, records=(), destination=None, archive=None, operation=None):
    """Preview exact products or a separate archive action. Never create a location here."""
    if action == "reinstate":
        return preview_reinstate(owner, operation)
    if action == "verify":
        return preview_verify(owner, archive)
    target = DataRoot.open(destination)
    if action == "restore":
        info = inspect_archive(archive)
        return preview_restore(owner, info.folder, target, purpose=tuple(info.uses))
    if not records or any(not r.selection or not r.authoritative for r in records):
        raise ValueError("Select registered products at their original owner")
    refs = dict.fromkeys(r.selection for r in records)
    if action == "quarantine":
        paths = [f.path for r in records for f in r.files]
        return preview_release(owner, refs, paths, action=action, destination=target)
    if action != "archive":
        raise ValueError("Unknown maintenance action")
    # Native trials also expose individual named results, often sharing the same files.
    # Preserve their references so retention can check each use against this one copy.
    for r in records:
        if r.selection.output == "native":
            refs.update(dict.fromkeys(Reference(r.batch, r.producer, key, member) for key, member, _ in r.outputs))
    items = {f"{r.producer} / {r.output}" + (f" / {r.member}" if r.member else ""): r for r in refs}
    if len(items) != len(refs):
        raise ValueError("Conflicting archive item names")
    choice = select(items, {"files": Use(tuple(items), unresolved=("External inputs and native reopening",))},
                    roots={batch_id(owner, require_owner=True): owner})
    return preview_archive(owner, choice, target)


def approval(plan):
    """Called by the initiating dialog only after explicit confirmation of this preview."""
    return Approval("Desktop user confirmed the displayed operation", (plan.key,), operation=plan.id)


def execute(plan, lookup, progress=None):
    operation = {"archive": create_archive, "verify": verify_archive, "restore": restore,
                 "quarantine": quarantine, "reinstate": reinstate}[plan.action]
    return operation(plan, lookup, progress=progress)
