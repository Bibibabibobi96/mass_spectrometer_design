"""Exact folder publication. Checkpoints live only in the initiating study until completion."""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path

from .archives import _digest, _stable, check_tree, inspect_archive
from .assets import copy_digest
from .index import decode, encode, operation_status, origin, read_index, transaction
from .locations import DataRoot
from .portable import member_path
from .results import Reference, _Inventory


def index_allowances(owner, roots, items, *, description_bytes=0):
    """Estimate small independent transactions, including dirty pages and their rollback journal."""
    # Allow for the recipe and both checkpoints, then only each producer's own file evidence.
    sizes = {Path(owner): 4*description_bytes}
    for item in items.values():
        if "files" in item and item["origin"][0] in roots:
            path = Path(roots[item["origin"][0]])
            sizes[path] = sizes.get(path, 0) + len(encode(item)) + 128*len(item["files"]) + 256
    for path, size in sizes.items():
        with read_index(path) as db:
            page = db.execute("PRAGMA page_size").fetchone()[0]
        sizes[path] = 2*(8 + (size+page-1)//page)*page
    return sizes


def checkpoint(owner, job, name, value):
    """Save one member or boundary, never rewrite a growing list for each file."""
    with transaction(owner) as db:
        if name == "recipe":
            db.execute("""CREATE TABLE IF NOT EXISTS archive_progress(
                job TEXT, name TEXT, value TEXT, PRIMARY KEY(job,name))""")
        db.execute("INSERT INTO archive_progress VALUES(?,?,?)", (job, name, encode(value)))


def checkpoints(owner, job):
    with read_index(owner) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='archive_progress'").fetchone():
            return {}
        rows = db.execute("SELECT name,value FROM archive_progress WHERE job=?", (job,))
        return {k: decode(raw) for k, raw in rows}


def published_archive(owner, ident, *, quarantine=None):
    """Resolve the actual signed-off manifest, including for an archive with no file producers."""
    entry = operation_status(owner, ident)
    if (not entry or entry["state"] != "completed" or entry["action"] not in
            ("archive", "migrate", "register", "resume") or "restored" in entry["result"]):
        raise ValueError("Require a completed archive publication")
    result = entry["result"]
    base = Path(result["folder"])
    root = DataRoot.open(base.parent.parent)
    info = root.path.stat()
    if entry["scope"]["destination"] != (root.id, str(base), info.st_dev, info.st_ino):
        raise ValueError("Archive root changed")
    folder = root.location("quarantine", quarantine)/base.relative_to(root.path) if quarantine else base
    with read_index(owner) as db:
        held = bool(db.execute("SELECT 1 FROM protections WHERE producer=?", (ident,)).fetchone())
    if not result["registered"] and not result.get("manifest"):
        raise ValueError("Unbound inline publication")
    archive = inspect_archive(folder, expected=result["published"])
    if archive.origins or result.get("manifest", archive.stamp) != archive.stamp:
        raise ValueError("Archive manifest changed")
    return root, base, archive, archive.stamp, result["registered"], held


def _directory(path, device):
    if path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError("Require an independent directory")
    info = path.stat()
    if info.st_dev != device or not info.st_ino:
        raise ValueError("Require the same verified volume and directory identity")
    return info.st_ino


def staging(destination, job, saved):
    """Reserve a private directory on the destination volume. Never adopt an existing tree."""
    if destination.status != "verified":
        raise ValueError("Unverified archive destination")
    root = destination.path
    device = root.stat().st_dev
    parent = root/".staging"
    stage = parent/job
    create = "stage" not in saved
    if create:
        parent.mkdir(exist_ok=True)
    _directory(parent, device)
    if create:
        stage.mkdir()
    identity = _directory(stage, device)
    if not create:
        if identity != saved["stage"]:
            raise ValueError("Different staging directory")
        for key, stamp in saved.items():
            if key.startswith("verified/"):
                _stable(stage/member_path(key.removeprefix("verified/")), stamp)
        if "ready" in saved:
            _stable(stage/("source.json" if "restore" in saved["recipe"] else "archive.json"), saved["ready"][1])
    return stage, identity


def _rename(source, target):
    """No replace or cross-volume copy fallback, including for an existing empty directory."""
    if os.name == "nt":
        source.rename(target)
    else:
        import ctypes
        api = ctypes.CDLL(None, use_errno=True)
        if not hasattr(api, "renameat2"):
            raise OSError("No exclusive rename on this platform")
        if api.renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), target)


def _flush(stream):
    stream.flush()
    os.fsync(stream.fileno())


def copy_member(stage, name, file, operation, expected, progress):
    """An interrupted unconfirmed part is isolated from all present and future payloads."""
    part = stage.parent/(operation+".part")
    _directory(stage.parent, stage.parents[1].stat().st_dev)
    _stable(file.path, file.stamp)
    with file.path.open("rb") as source, part.open("xb") as target:
        digest = copy_digest(source, target, limit=file.stamp[2], progress=progress)
        _flush(target)
    _stable(file.path, file.stamp)
    if expected and digest != expected:
        raise ValueError(f"Source digest conflict: {name}")
    return dict(source=file.stamp, stamp=_stable(part), digest=digest, part=part.name)


def verify_member(stage, name, saved):
    """Reopen the actual copy. A cold restart may find either side of the exclusive rename."""
    path = stage/member_path(name)
    part = stage.parent/member_path(saved["part"])
    device = stage.parents[1].stat().st_dev
    _directory(stage, device)
    if not path.exists():
        folder = stage
        for segment in path.parent.relative_to(stage).parts:
            folder /= segment
            folder.mkdir(exist_ok=True)
            _directory(folder, device)
        _stable(part, saved["stamp"])
        _rename(part, path)
    # On POSIX the move changes ctime. Check the actual member and attest its post-move stamp.
    stamp = _stable(path)
    if stamp[:4] != saved["stamp"][:4] or _digest(path, stamp) != saved["digest"]:
        raise ValueError(f"Copied content mismatch: {name}")
    return stamp


def prepare_manifest(stage, selection, saved, operation):
    if _directory(stage, stage.parents[1].stat().st_dev) != saved["stage"]:
        raise ValueError("Archive staging changed")
    raw = selection.description({n: saved[n]["digest"] for n in selection.files})
    version = selection.id, sha256(raw).hexdigest()
    path = stage/selection.manifest
    if not path.exists():
        part = stage.parent/(operation+".manifest")
        with part.open("xb") as stream:
            stream.write(raw)
            _flush(stream)
        _rename(part, path)
    archive = inspect_archive(stage, expected=version)
    archive.check_absences(None)
    return archive


def confirm_folder(folder, device, saved, archive=None):
    """Carry a verified set across an in-volume directory rename only with matching identities."""
    if _directory(folder, device) != saved["stage"]:
        raise ValueError("Different archive directory")
    version, manifest = saved["ready"]
    name = "source.json" if "restore" in saved["recipe"] else "archive.json"
    if archive is None:
        archive = inspect_archive(folder, expected=version)
    if (archive.folder, archive.version, archive.stamp) != (folder, version, manifest):
        raise ValueError("Archive manifest changed")
    stamps = {name: manifest}
    for key, meta in archive.files.items():
        if "verified/"+key not in saved or saved[key]["digest"] != meta["sha256"]:
            raise ValueError(f"Missing independent verification: {key}")
        stamps[key] = saved["verified/"+key]
    check_tree(folder, expected=stamps)
    return archive


def publish_archive(stage, destination, saved, prepared):
    target = destination.location("studies" if "restore" in saved["recipe"] else "archives", saved["ready"][0][0])
    device = destination.path.stat().st_dev
    archive = confirm_folder(stage, device, saved, prepared)
    target.parent.mkdir(exist_ok=True)
    _directory(target.parent, device)
    _rename(stage, target)
    if _directory(target, device) != saved["stage"]:
        raise ValueError("Different published directory")
    _stable(target/("source.json" if archive.origins else "archive.json"), archive.stamp)
    return replace(archive, folder=target)


def register_archive(root, batch, destination, archive, saved):
    """Record just this producer's coverage at this version and place. Never read payloads again."""
    ident, digest = archive.version
    manifest = saved["ready"][1]
    if destination.location("archives", ident) != archive.folder:
        raise ValueError("Archive moved during registration")
    with transaction(root) as db:
        if origin(db) != batch:
            raise ValueError("Different producing study")
        db.execute("""CREATE TABLE IF NOT EXISTS archived(
            result TEXT, root TEXT, archive TEXT, folder TEXT, digest TEXT, manifest TEXT, purposes TEXT, files TEXT,
            PRIMARY KEY(result,root,archive))""")
        view = _Inventory(db, root)
        for label, item in archive.items.items():
            if "value" in item or item["origin"][0] != batch:
                continue
            ref = Reference(*item["origin"])
            record = view.read(ref, verify=True)
            if record.method != item["schema"]:
                raise ValueError("Producer method changed")
            current = {f.path: f for f in record.files}
            stamps = {}
            for name in item["files"]:
                relative = name.removeprefix(f"data/{batch}/")
                source = current[root/relative]
                if source.status != "verified" or source.links != 1 or source.stamp != saved[name]["source"]:
                    raise ValueError(f"Producer changed: {name}")
                stamps[relative] = _stable(archive.folder/name, saved["verified/"+name])
            key = encode(ref), destination.id, ident
            uses = [name for name, use in archive.uses.items() if label in use["requires"]]
            value = str(destination.path), digest, encode(manifest), encode(uses), encode(stamps)
            old = db.execute("""SELECT folder,digest,manifest,purposes,files FROM archived
                                WHERE result=? AND root=? AND archive=?""", key).fetchone()
            if not old:
                db.execute("INSERT INTO archived VALUES(?,?,?,?,?,?,?,?)", (*key, *value))
            elif tuple(old) != value:
                raise ValueError("Conflicting archive registration")
        _stable(archive.folder/"archive.json", manifest)
