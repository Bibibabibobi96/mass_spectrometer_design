"""Portable research descriptions. Inspecting one never opens a batch or a payload."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import stat
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, NamedTuple
from uuid import UUID, uuid4

from .assets import _file_info, file_info, fingerprint
from .index import batch_id, encode, snapshot
from .portable import member_path, parse_parameters
from .results import File, Reference, bind_published, bindings, end_protection, inventory, record_result
from .retention import Preview, preview


_FORMAT = "msdesign.archive/2"
_RESTORE = "msdesign.restore/1"


class Inline(NamedTuple):
    """A versioned small record in its producer's own representation."""
    origin: str
    schema: str
    value: object
    sources: tuple = ()


class Use(NamedTuple):
    requires: tuple[str, ...]
    external: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    bindings: Mapping | None = None


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _names(values):
    return isinstance(values, (tuple, list)) and all(map(_name, values)) and len(set(values)) == len(values)


def _paths(paths):
    seen = set()
    for path in paths:
        if not _name(path) or not member_path(path).startswith("data/"):
            raise ValueError("Expected relative archive data path")
        key = path.casefold()
        if key in seen:
            raise ValueError("Duplicate archive path")
        seen.add(key)
    if any(parent.as_posix().casefold() in seen for path in paths for parent in Path(path).parents):
        raise ValueError("Archive path is also a directory")


def _validate(items, files, uses):
    if not items or not uses or not all(isinstance(d, Mapping) and all(map(_name, d)) for d in (items, files, uses)):
        raise ValueError("Specify named items, files and purposes")
    _paths(files)
    used, origins = set(), set()
    for item in items.values():
        source = item["origin"]
        inline = "value" in item
        if (not _name(item["schema"]) or not isinstance(item["sources"], (list, tuple))
                or encode(source) in origins or inline != _name(source)):
            raise ValueError("Invalid or repeated archive identity")
        origins.add(encode(source))
        if inline:
            if {"files", "members", "absent", "partial"}.intersection(item):
                raise ValueError("Expected one content representation")
            continue
        if (not isinstance(source, (tuple, list)) or len(source) != 4 or not all(map(_name, source[:3]))
                or source[3] is not None and not _name(source[3]) or not item["files"] or not _names(item["files"])):
            raise ValueError("Missing result identity or members")
        used.update(item["files"])
        absent = item.get("absent", ())
        if (not _names(absent) or any("/" in member_path(n) for n in absent)
                or {n.casefold() for n in absent} & {Path(n).name.casefold() for n in item["files"]}):
            raise ValueError("Inconsistent absence evidence")
        if type(item.get("partial", False)) is not bool:
            raise ValueError("Invalid member selection")
        for key, names in item.get("members", {}).items():
            if not _name(key) or not names or not _names(names) or not set(names) <= set(item["files"]):
                raise ValueError("Unbound result member")
    if used != files.keys():
        raise ValueError("Unbound archive content")
    for use in uses.values():
        needs = use["requires"]
        if (not needs or not _names(needs) or not set(needs) <= items.keys()
                or not all(_names(use.get(k, ())) for k in ("external", "conditions", "unresolved"))):
            raise ValueError("Invalid use or unspecified dependency")
        bindings = use.get("bindings")
        if bindings is not None:
            allowed = {n for key in needs for n in items[key].get("files", ())}
            if not isinstance(bindings, Mapping) or not bindings or not set(bindings.values()) <= allowed:
                raise ValueError("Unbound use input")
            _paths(["data/" + role for role in bindings])


def _stable(path, expected=None):
    stamp, links = file_info(path)
    if path.resolve(strict=True) != path or links != 1 or not stamp[1] or expected and tuple(stamp) != expected:
        raise ValueError(f"Linked or changed archive member: {path}")
    return tuple(stamp)


def _check_absences(item, paths):
    if item.get("absent"):
        for folder in {p.parent for p in paths}:
            for absent in item["absent"]:
                try:
                    (folder/absent).lstat()
                except FileNotFoundError:
                    continue
                raise ValueError(f"Unexpected member contradicts declared absence: {absent}")


def _digest(path, stamp):
    value = fingerprint(path)
    _stable(path, stamp)
    return value


class _Copy(NamedTuple):
    path: Path
    stamp: tuple


@dataclass(frozen=True, slots=True)
class Selection:
    selected: tuple[str, ...]
    items: Mapping
    uses: Mapping
    files: Mapping[str, File | _Copy]
    roots: Mapping[str, Path]
    reviews: tuple[Preview, ...]
    id: str
    created_at: str
    expected: Mapping
    inputs: Mapping | None = None
    blockers: tuple = ()

    @property
    def manifest(self):
        return "source.json" if self.inputs else "archive.json"

    @property
    def payload_bytes(self):
        return sum(f.stamp[2] for f in self.files.values())

    def description(self, digests):
        if any(digests[n] != value for n, value in self.expected.items()):
            raise ValueError("Source differs from retained digest")
        files = {name: dict(size=f.stamp[2], sha256=digests[name]) for name, f in self.files.items()}
        data = dict(format=_FORMAT, id=self.id, created_at=self.created_at,
                    items=self.items, files=files, uses=self.uses)
        if self.inputs:
            data.update(format=_RESTORE, origins={k: v["version"] for k, v in self.inputs.items()})
        return encode(data).encode()

    @property
    def description_bytes(self):
        return len(self.description(dict.fromkeys(self.files, "0"*64) | dict(self.expected)))

    def describe(self):
        """Explicit first content attestation. The destination still needs independent verification."""
        digests = {n: _digest(f.path, _stable(f.path, f.stamp)) for n, f in self.files.items()}
        return self.description(digests)

    def recipe(self):
        """Private restart information. Host locations never enter the portable file map."""
        if self.inputs:
            return dict(id=self.id, created_at=self.created_at, roots={}, restore=self.inputs)
        return dict(id=self.id, created_at=self.created_at, items=self.items, uses=self.uses,
                    roots={k: str(v) for k, v in self.roots.items()}, selected=self.selected, expected=self.expected)

    def refresh(self):
        fresh = reselect(self.recipe())
        if (fresh.items != self.items or fresh.files.keys() != self.files.keys()
                or any((f.path, f.stamp) != (fresh.files[n].path, fresh.files[n].stamp) for n, f in self.files.items())):
            raise ValueError("Selection changed, create a new archive version")
        return fresh


def reselect(recipe):
    if "restore" in recipe:
        return recovery(recipe["restore"], ident=recipe["id"], created=recipe["created_at"])

    def original(n):
        _, batch, relative = n.split("/", 2)
        return Path(recipe["roots"][batch])/member_path(relative)

    values = recipe["items"]
    items = {k: Inline(**v) if "value" in v else Reference(*v["origin"]) for k, v in values.items()}
    uses = {k: Use(**v) for k, v in recipe["uses"].items()}
    fresh = select(items, uses, roots=recipe["roots"], selected=recipe["selected"],
                   absent={k: v["absent"] for k, v in values.items() if "absent" in v},
                   members={k: [original(n) for n in v["files"]] for k, v in values.items() if v.get("partial")},
                   expected={original(n): h for n, h in recipe["expected"].items()})
    return replace(fresh, id=recipe["id"], created_at=recipe["created_at"])


def _result(record, root, subset, files):
    if not record.authoritative or not record.files:
        raise ValueError("Require authoritative recorded evidence")
    if subset is not None and (not subset or not subset <= {f.path for f in record.files}):
        raise ValueError("Unregistered selection member")
    paths = {}
    for file in record.files:
        if subset is not None and file.path not in subset:
            continue
        if file.status != "verified" or file.links != 1:
            raise ValueError(f"Unverified or linked result: {file.path}")
        relative = file.path.relative_to(root).as_posix()
        path = f"data/{record.batch}/{relative}"
        if files.setdefault(path, file).stamp != file.stamp:
            raise ValueError("Conflicting archive evidence")
        paths[relative if record.kind == "record" else file.path.name] = path
    ref = record.selection
    # Preserve producer-defined members even when the user requested the entire output.
    groups = {m: [paths[n] for n in names if n in paths] for k, m, names in record.outputs
              if k == ref.output and m and ref.member is None and any(n in paths for n in names)}
    sources, absent = [], set()
    for s in record.sources:
        if isinstance(s, Reference):
            sources.append(s)
        elif s[1] is None:
            absent.add(Path(s[0]).name)
        else:
            sources.append((Path(s[0]).name, s[1]))
    item = dict(origin=ref, schema=record.method, sources=sources, files=tuple(paths.values()))
    if groups:
        item["members"] = groups
    if len(paths) < len(record.files):
        item["partial"] = True
    if absent:
        item["absent"] = sorted(absent)
    return item


def select(items, uses, *, roots=None, selected=None, absent=None, members=None, expected=None):
    """Select explicit results plus direct requirements. Leave unrelated catalogue entries alone."""
    uses = {name: use._asdict() for name, use in uses.items()}
    required = {n for use in uses.values() for n in use["requires"]}
    if selected is None:
        selected = sorted(required)
    if not _names(selected) or not selected or not required.union(selected) <= items.keys():
        raise ValueError("Unknown or empty archive selection")
    groups, content, files, reviews, locations = {}, {}, {}, [], {}
    for name in sorted(required.union(selected)):
        value = items[name]
        if isinstance(value, Inline):
            content[name] = value._asdict()
        elif isinstance(value, Reference):
            groups.setdefault(value.batch, {})[name] = value
        else:
            raise TypeError("Specify a recorded result or a versioned small record")
    subsets = {k: set(map(Path, paths)) for k, paths in (members or {}).items()}
    for batch, group in groups.items():
        if not roots or batch not in roots:
            raise ValueError("Specify the producing batch location")
        root = locations[batch] = Path(roots[batch]).resolve(strict=True)
        review = preview(root, group.values())
        reviews.append(review)
        by_result = {r.selection: r for r in review.records}
        for name, ref in group.items():
            content[name] = _result(by_result[ref], root, subsets.pop(name, None), files)
    if subsets:
        raise ValueError("Members must belong to a selected result")
    for name, missing in (absent or {}).items():
        if name not in content or "files" not in content[name]:
            raise ValueError("Absence must belong to a selected file set")
        if "absent" in content[name] and set(missing) != set(content[name]["absent"]):
            raise ValueError("Inconsistent absence evidence")
        content[name]["absent"] = missing
    names = {f.path: n for n, f in files.items()}
    for use in uses.values():
        if use["bindings"] is not None:
            use["bindings"] = {k: names.get(Path(p), str(p)) for k, p in use["bindings"].items()}
    retained = {}
    for path, digest in (expected or {}).items():
        if Path(path) not in names or len(digest) != 64 or bytes.fromhex(digest).hex() != digest:
            raise ValueError("Expected a selected file and a SHA-256 digest")
        retained[names[Path(path)]] = digest
    _validate(content, files, uses)
    for item in content.values():
        _check_absences(item, (files[n].path for n in item.get("files", ())))
    return Selection(tuple(sorted(selected)), snapshot(content), snapshot(uses), MappingProxyType(files),
                     MappingProxyType(locations), tuple(reviews), uuid4().hex,
                     datetime.now(timezone.utc).isoformat(), snapshot(retained))


@dataclass(frozen=True, slots=True)
class Archive:
    folder: Path
    version: tuple[str, str]
    items: Mapping
    files: Mapping
    uses: Mapping
    created_at: str
    stamp: tuple
    origins: Mapping | None = None

    def members(self, purpose=None):
        if purpose is None:
            return tuple(self.files)
        return tuple(dict.fromkeys(n for key in self.uses[purpose]["requires"]
                                   for n in self.items[key].get("files", ())))

    def bindings(self, purpose):
        """Resolve only declared archive members. This never runs a program or follows old paths."""
        return {k: self.folder/n for k, n in (self.uses[purpose].get("bindings") or {}).items()}

    def check_absences(self, purpose):
        keys = self.uses[purpose]["requires"] if purpose else self.items
        for k in keys:
            item = self.items[k]
            _check_absences(item, (self.folder/n for n in item.get("files", ())))


def _manifest(folder):
    restored = (folder/"source.json").exists()
    if restored and (folder/"archive.json").exists():
        raise ValueError("Ambiguous manifest")
    return folder / ("source.json" if restored else "archive.json")


def inspect_archive(folder, *, expected=None):
    """Read just one manifest. A portable source description never grants production authority."""
    folder = Path(folder).absolute()
    path = _manifest(folder)
    restored = path.name == "source.json"
    stamp = _stable(path)
    raw = path.read_bytes()
    _stable(path, stamp)
    data = parse_parameters(raw)
    if data.get("format") != (_RESTORE if restored else _FORMAT):
        raise ValueError("Unsupported archive format")
    try:
        version = data["id"], sha256(raw).hexdigest()
        if UUID(hex=version[0]).hex != version[0] or expected is not None and version != expected:
            raise ValueError("Archive version conflict")
        if datetime.fromisoformat(data["created_at"]).utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("Expected UTC creation time")
        items, files, uses = data["items"], data.get("files", {}), data["uses"]
        _validate(items, files, uses)
        for entry in files.values():
            digest = entry["sha256"]
            if (type(entry["size"]) is not int or entry["size"] <= 0 or len(digest) != 64
                    or bytes.fromhex(digest).hex() != digest):
                raise ValueError("Invalid archive file evidence")
        origins = data["origins"] if restored else None
        if restored:
            if not isinstance(origins, dict) or not origins:
                raise ValueError("Missing recovery origins")
            for key, (ident, digest) in origins.items():
                if UUID(hex=ident).hex != ident or len(digest) != 64 or bytes.fromhex(digest).hex() != digest:
                    raise ValueError("Invalid recovery origin")
                if key:
                    member_path(key)
        return Archive(folder, version, snapshot(items), snapshot(files), snapshot(uses), data["created_at"], stamp,
                       snapshot(origins))
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Malformed archive description") from exc


class RestoreSource(NamedTuple):
    folder: Path
    purposes: tuple[str, ...]
    expected: tuple[str, str] | None = None
    selected: tuple[str | tuple[str, str], ...] = ()


def recovery(sources, *, ident=None, created=None):
    """Project declared dependencies once. Only explicit aliases combine separate archives."""
    items, uses, files, expected, inputs = {}, {}, {}, {}, {}
    blockers, selected = [], []
    for alias, spec in sources.items():
        if (alias or len(sources) > 1) and (not alias or "/" in member_path(alias)):
            raise ValueError("Specify a single source alias")
        if isinstance(spec, RestoreSource):
            spec = dict(path=spec.folder, purposes=spec.purposes, selected=spec.selected,
                        version=spec.expected, anchored=spec.expected is not None)
        a = inspect_archive(spec["path"], expected=spec["version"])
        purposes, extra, subsets = spec["purposes"], [], {}
        for key in spec["selected"]:
            if isinstance(key, tuple):
                key, member = key
                if member not in a.items[key].get("members", {}):
                    raise ValueError("Unknown result member")
                subsets.setdefault(key, set()).add(member)
            if key not in extra:
                extra.append(key)
        if not _names(purposes) or not _names(extra) or not (purposes or extra):
            raise ValueError("Select named purposes or items")
        if not set(purposes) <= a.uses.keys() or not set(extra) <= a.items.keys():
            raise ValueError("Unknown recovery selection")
        inputs[alias] = dict(spec, path=str(a.folder), version=a.version)
        prefix = alias + "/" if alias else ""
        chosen = set(extra)
        for purpose in purposes:
            chosen.update(a.uses[purpose]["requires"])
        projection = {k: dict(a.items[k]) for k in sorted(chosen)}
        for k, subset in subsets.items():
            if k in spec["selected"] or any(k in a.uses[u]["requires"] for u in purposes):
                raise ValueError("Cannot narrow a required result")
            item = projection[k]
            members = {m: ns for m, ns in item["members"].items() if m in subset}
            item.update(partial=True, members=members, files=tuple(dict.fromkeys(n for ns in members.values() for n in ns)))
        names = {n: "data/"+prefix+n[5:] for item in projection.values() for n in item.get("files", ())}
        for n in sorted(names):
            path, meta = a.folder/n, a.files[n]
            try:
                stamp = _stable(path)
                if stamp[2] != meta["size"]:
                    raise ValueError("Length changed")
            except (ValueError, OSError, RuntimeError) as exc:
                blockers.append(f"{path}: {exc}")
                stamp = (None, None, meta["size"])
            files[names[n]] = _Copy(path, stamp)
            expected[names[n]] = meta["sha256"]
        for k, item in projection.items():
            if "files" in item:
                _check_absences(item, (a.folder/n for n in item["files"]))
                item["files"] = [names[n] for n in item["files"]]
                if "members" in item:
                    item["members"] = {m: [names[n] for n in ns] for m, ns in item["members"].items()}
            items[prefix+k] = item
        for purpose in purposes:
            use = dict(a.uses[purpose])
            use["requires"] = [prefix+k for k in use["requires"]]
            if use.get("bindings"):
                use["bindings"] = {k: names[n] for k, n in use["bindings"].items()}
            uses[prefix+purpose] = use
        if extra:
            if prefix+"selected" in uses:
                raise ValueError("Conflicting selection name")
            uses[prefix+"selected"] = Use(tuple(prefix+k for k in extra))._asdict()
        selected.extend(prefix+k for k in sorted(chosen))
    _validate(items, files, uses)
    return Selection(tuple(sorted(selected)), snapshot(items), snapshot(uses), MappingProxyType(files),
                     snapshot({}), (), ident or uuid4().hex, created or datetime.now(timezone.utc).isoformat(),
                     snapshot(expected), snapshot(inputs), tuple(blockers))


class Member(NamedTuple):
    path: str
    status: str
    stamp: tuple = ()


class Evidence(NamedTuple):
    version: tuple[str, str]
    purpose: str
    aspect: str
    outcome: str
    basis: str
    scope: str


@dataclass(frozen=True, slots=True)
class Check:
    archive: Archive
    purpose: str | None
    members: tuple[Member, ...]
    evidence: tuple[Evidence, ...]

    @property
    def content(self):
        states = {m.status for m in self.members}
        return next((s for s in ("conflict", "missing", "unverified") if s in states), "verified")

    @property
    def verified_bytes(self):
        return sum(self.archive.files[m.path]["size"] for m in self.members if m.status == "verified")

    @property
    def requirements(self):
        return self.archive.uses[self.purpose] if self.purpose else None

    def attest(self, aspect, outcome, basis, *, context=()):
        """Bind the caller's observation to this use, its material inputs and relevant conditions."""
        scope = encode((str(self.archive.folder), self.members, context))
        if (not self.purpose or aspect not in ("source", "recovery", "science", "native")
                or outcome not in ("confirmed", "rejected", "insufficient", "not_applicable")
                or not _name(basis) or outcome == "confirmed" and self.content != "verified"):
            raise ValueError("Unbound recovery evidence")
        return Evidence(self.archive.version, self.purpose, aspect, outcome, basis, sha256(scope.encode()).hexdigest())

    def bindings(self):
        """Resolve verified bytes only. External requirements still need their own explicit inputs."""
        if not self.purpose or self.content != "verified":
            raise ValueError("Require verified inputs for a declared use")
        self.archive.check_absences(self.purpose)
        for member in self.members:
            _stable(self.archive.folder/member.path, member.stamp)
        return MappingProxyType(self.archive.bindings(self.purpose))

    @property
    def support(self):
        """Independent data coverage describes the declared use, not a successful scientific read."""
        states = {key: "unchecked" for key in ("source", "science", "native", "recovery")}
        states.update((e.aspect, e.outcome) for e in self.evidence)
        present = all(m.stamp for m in self.members)
        states["members"] = "present" if present else "incomplete"
        states["content"] = self.content
        states["independence"] = ("unspecified" if not self.purpose else "unknown" if self.requirements.get("unresolved")
                                  else "external" if self.requirements.get("external")
                                  else "self-contained" if self.content == "verified" else self.content)
        return MappingProxyType(states)


def check_tree(folder, names=(), *, expected=None):
    """An exhaustive publication or audit also rejects unlisted files and redirected directories."""
    folder = Path(folder)
    if folder.resolve(strict=True) != folder or not folder.is_dir():
        raise ValueError("Linked archive directory")
    paths = {folder / member_path(n): n for n in (names if expected is None else expected)}
    directories = {p for file in paths for p in file.parents if folder in p.parents}
    pending = [folder]
    while pending:
        for path in pending.pop().iterdir():
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("Linked archive member")
            if stat.S_ISDIR(info.st_mode) and path in directories:
                pending.append(path)
            elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path not in paths:
                raise ValueError(f"Unexpected archive member: {path}")
            elif expected is not None:
                name = paths.pop(path)
                if _file_info(path, info) != (list(expected[name]), 1):
                    raise ValueError(f"Changed archive member: {path}")
    if expected is not None and paths:
        raise ValueError(f"Missing archive member: {next(iter(paths))}")


def check_archive(folder, purpose=None, *, expected=None, deep=False, previous=None, evidence=(),
                  contexts=None, before=None, progress=None):
    """Verify only named members. Reuse an explicit attestation only at the same unchanged location."""
    return _check(inspect_archive(folder, expected=expected), purpose, deep=deep, previous=previous,
                  evidence=evidence, contexts=contexts, before=before, progress=progress)


def _check(archive, purpose, *, deep=False, previous=None, evidence=(), contexts=None, before=None, progress=None):
    archive.check_absences(purpose)
    known = {}
    if previous is not None:
        if previous.archive.version != archive.version:
            raise ValueError("Different archive version")
        if previous.archive.folder == archive.folder:
            known = {m.path: m.stamp for m in previous.members if m.status == "verified"}
    evidence = tuple(evidence)
    if len({e.aspect for e in evidence}) != len(evidence):
        raise ValueError("Ambiguous evidence for one aspect")
    results = []
    for name in archive.members(purpose):
        if before is not None:
            before()
        path = archive.folder / name
        entry, stamp = archive.files[name], ()
        try:
            stamp = _stable(path)
            if stamp[2] != entry["size"]:
                status = "conflict"
            elif stamp == known.get(name):
                status = "verified"
            elif deep:
                status = "verified" if _digest(path, stamp) == entry["sha256"] else "conflict"
            else:
                status = "unverified"
        except FileNotFoundError:
            status = "missing"
        except (ValueError, RuntimeError):
            status = "conflict"
        except OSError:
            status = "unverified"
        results.append(Member(name, status, stamp))
        if progress is not None:
            progress(results[-1])
    if deep and purpose is None:
        docs = ("source.json", "index.sqlite") if archive.origins else ("archive.json",)
        check_tree(archive.folder, (*docs, *archive.files))
    report = Check(archive, purpose, tuple(results), evidence)
    for fact in evidence:
        if fact != report.attest(fact.aspect, fact.outcome, fact.basis, context=(contexts or {}).get(fact.aspect, ())):
            raise ValueError("Changed evidence scope")
    return report


def verify_selection(initial, *, before, progress):
    """Deep-read a freshly admitted selection once, then close over changes during callbacks."""
    archive, purpose = initial.archive, initial.purpose
    report = _check(archive, purpose, deep=True, before=before, progress=progress)
    after = _check(archive, purpose)
    _stable(_manifest(archive.folder), archive.stamp)
    if (after.members != initial.members
            or any(m.stamp != old.stamp for m, old in zip(report.members, initial.members, strict=True))):
        raise ValueError("Approved member changed during verification")
    return report


def admit_restore(check):
    """Explicitly adopt one complete projection as new study inputs, never as past attempts."""
    a = check.archive
    if not a.origins or check.purpose or check.content != "verified":
        raise ValueError("Require a verified restoration")
    check_tree(a.folder, ("source.json", *a.files))
    stamps = {m.path: m.stamp for m in check.members}
    stamps["source.json"] = _stable(a.folder/"source.json")
    inspect_archive(a.folder, expected=a.version)
    outputs = [("input", use, ("source.json", *a.members(use))) for use in a.uses]
    sources = [Reference(*item["origin"]) for item in a.items.values() if "files" in item]
    return record_result(a.folder, a.version[0], outputs, basis=encode(a.version), sources=sources, expected=stamps)


def switch_binding(consumer, previous, claim, check, *, stopped, contexts=None):
    """Replace one explicit dependency. Interruption can retain both holds, never release a file."""
    a, use = check.archive, check.purpose
    if (not a.origins or stopped is not True or claim.reason != "binding" or claim.purpose != use
            or claim.owner != batch_id(consumer, require_owner=True) or claim not in bindings(consumer)
            or claim.result.batch != batch_id(previous, require_owner=True)):
        raise ValueError("Require a stopped dependency for this consumer and use")
    fresh = check_archive(a.folder, use, expected=a.version, previous=check, evidence=check.evidence,
                          contexts=contexts)
    if (fresh.support["independence"] != "self-contained"
            or any(fresh.support[k] != "confirmed" for k in ("source", "recovery"))
            or any(fresh.support[k] not in ("confirmed", "not_applicable") for k in ("science", "native"))):
        raise ValueError("Insufficient independent recovery evidence")
    if not any(a.items[k]["origin"] == claim.result and not a.items[k].get("partial")
               for k in fresh.requirements["requires"]):
        raise ValueError("No whole replacement for this exact result")
    ref = Reference(batch_id(a.folder, require_owner=True), a.version[0], "input", use)
    record, = inventory(a.folder, [ref], verify=True)
    if record.method != encode(a.version) or set(f.path for f in record.files) != {
            a.folder/"source.json", *(a.folder/m.path for m in fresh.members)}:
        raise ValueError("Different admitted recovery")
    bind_published(consumer, a.folder, ref, kind="record", purpose=use)
    if not end_protection(previous, claim, stopped=True, consumer=consumer):
        raise ValueError("Old protection unavailable")
    return ref
