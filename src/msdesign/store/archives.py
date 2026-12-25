"""Portable research descriptions. Inspecting one never opens a batch or a payload."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, NamedTuple
from uuid import UUID, uuid4

from .assets import file_info, fingerprint
from .index import encode, snapshot
from .portable import member_path, parse_parameters
from .results import File, Reference
from .retention import Preview, preview


_FORMAT = "msdesign.archive/1"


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
                or not all(_names(use.get(k, ())) for k in ("external", "conditions"))):
            raise ValueError("Invalid use or unspecified dependency")


def _stable(path, expected=None):
    stamp, links = file_info(path)
    if path.resolve(strict=True) != path or links != 1 or not stamp[1] or expected and tuple(stamp) != expected:
        raise ValueError(f"Linked or changed archive member: {path}")
    return tuple(stamp)


def _digest(path, stamp):
    value = fingerprint(path)
    _stable(path, stamp)
    return value


@dataclass(frozen=True, slots=True)
class Selection:
    selected: tuple[str, ...]
    items: Mapping
    uses: Mapping
    files: Mapping[str, File]
    roots: Mapping[str, Path]
    reviews: tuple[Preview, ...]
    id: str
    created_at: str

    @property
    def payload_bytes(self):
        return sum(f.stamp[2] for f in self.files.values())

    def _description(self, digests):
        files = {name: dict(size=f.stamp[2], sha256=digests[name]) for name, f in self.files.items()}
        return encode(dict(format=_FORMAT, id=self.id, created_at=self.created_at,
                           items=self.items, files=files, uses=self.uses)).encode()

    @property
    def description_bytes(self):
        return len(self._description(dict.fromkeys(self.files, "0"*64)))

    def describe(self):
        """Explicit first content attestation. The destination still needs independent verification."""
        digests = {n: _digest(f.path, _stable(f.path, f.stamp)) for n, f in self.files.items()}
        return self._description(digests)

    def refresh(self):
        """Review the same scope again without admitting new items or changing archive identity."""
        items = {k: Inline(**v) if "value" in v else Reference(*v["origin"]) for k, v in self.items.items()}
        uses = {k: Use(**v) for k, v in self.uses.items()}
        absent = {k: v["absent"] for k, v in self.items.items() if "absent" in v}
        members = {k: tuple(self.files[n].path for n in v["files"]) for k, v in self.items.items() if v.get("partial")}
        fresh = select(items, uses, roots=self.roots, selected=self.selected, absent=absent, members=members)
        if (fresh.items != self.items or fresh.files.keys() != self.files.keys()
                or any((f.path, f.stamp) != (fresh.files[n].path, fresh.files[n].stamp) for n, f in self.files.items())):
            raise ValueError("Selection changed, create a new archive version")
        return replace(fresh, id=self.id, created_at=self.created_at)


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


def select(items, uses, *, roots=None, selected=None, absent=None, members=None):
    """Select explicit results plus direct requirements. Leave unrelated catalogue entries alone."""
    uses = snapshot({name: use._asdict() for name, use in uses.items()})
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
    _validate(content, files, uses)
    return Selection(tuple(sorted(selected)), snapshot(content), uses, MappingProxyType(files),
                     MappingProxyType(locations), tuple(reviews),
                     uuid4().hex, datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True, slots=True)
class Archive:
    folder: Path
    version: tuple[str, str]
    items: Mapping
    files: Mapping
    uses: Mapping
    created_at: str

    def members(self, purpose=None):
        if purpose is None:
            return tuple(self.files)
        return tuple(dict.fromkeys(n for key in self.uses[purpose]["requires"]
                                   for n in self.items[key].get("files", ())))

    def provenance(self, purpose):
        """The selected recovery receipt must not leak other inline records."""
        use = self.uses[purpose]
        return encode(dict(version=self.version, purpose=purpose, use=use,
                           items={k: self.items[k] for k in use["requires"]})).encode()

    def check_absences(self, purpose):
        keys = self.uses[purpose]["requires"] if purpose else self.items
        for k in keys:
            item = self.items[k]
            for absent in item.get("absent", ()):
                for folder in {(self.folder/n).parent for n in item["files"]}:
                    path = folder/absent
                    try:
                        path.lstat()
                    except FileNotFoundError:
                        continue
                    raise ValueError(f"Unexpected member contradicts declared absence: {absent}")


def inspect_archive(folder, *, expected=None):
    """Read only archive.json. An externally retained version can detect a substituted description."""
    folder = Path(folder).absolute()
    path = folder / "archive.json"
    stamp = _stable(path)
    raw = path.read_bytes()
    _stable(path, stamp)
    data = parse_parameters(raw)
    if data.get("format") != _FORMAT:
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
        return Archive(folder, version, snapshot(items), snapshot(files), snapshot(uses), data["created_at"])
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Malformed archive description") from exc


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

    @property
    def support(self):
        """Independent data coverage describes the declared use, not a successful scientific read."""
        states = {key: "unchecked" for key in ("source", "science", "native", "recovery")}
        states.update((e.aspect, e.outcome) for e in self.evidence)
        present = all(m.stamp for m in self.members)
        states["members"] = "present" if present else "incomplete"
        states["content"] = self.content
        states["independence"] = ("unspecified" if not self.purpose else "external" if self.requirements.get("external")
                                  else "self-contained" if self.content == "verified" else self.content)
        return MappingProxyType(states)


def check_archive(folder, purpose=None, *, expected=None, deep=False, previous=None, evidence=(),
                  before=None, progress=None):
    """Verify only named members. Reuse an explicit attestation only at the same unchanged location."""
    archive = inspect_archive(folder, expected=expected)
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
    for fact in evidence:
        if (fact.version != archive.version or not purpose or fact.purpose != purpose
                or fact.aspect not in ("source", "recovery", "science", "native")
                or fact.outcome not in ("confirmed", "rejected", "insufficient", "not_applicable") or not _name(fact.basis)):
            raise ValueError("Unbound recovery evidence")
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
    return Check(archive, purpose, tuple(results), evidence)
