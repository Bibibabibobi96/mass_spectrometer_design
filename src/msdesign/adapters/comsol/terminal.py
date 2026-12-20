"""Bind an explicit COMSOL wall layout to a fixed release. No implicit solve or fallback."""

from base64 import b64encode
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from ...particles.release import ids
from ...physics.quantities import boolean, integer, real64
from ...physics.species import ELEMENTARY_CHARGE_C
from ...tracing.observations import Observation
from ...tracing.terminal import (Attribution, BoundaryEvent, BoundaryKind, Loss, ParticleStatus,
                                 State, StopReason, TrackEnd, boundary_key)
from .batch import _batch, _model_request


def _tag(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise ValueError("Invalid COMSOL tag")
    return value


@dataclass(frozen=True)
class WallBinding:
    tag: str
    faces: tuple[int, ...]
    action: str
    kind: BoundaryKind
    target: tuple[str, str]
    absorbing: bool = False

    @classmethod
    def electrode(cls, report, instance, electrode, *, tag, action, absorbing=False):
        from .geometry import _names

        name = _names(instance, electrode.body.name, electrode.group)["name"]
        return cls(tag, report["boundaries"][name], action, BoundaryKind.ELECTRODE,
                   (instance, electrode.body.name), absorbing)

    def __post_init__(self):
        _tag(self.tag)
        faces = tuple(sorted(map(integer, self.faces)))
        if not faces or faces[0] <= 0 or len(set(faces)) != len(faces):
            raise ValueError("Wall IDs must be unique and positive")
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "kind", BoundaryKind(self.kind))
        if self.action not in ("Freeze", "Stick", "Disappear", "Bounce"):
            raise ValueError("Unsupported wall condition")
        if self.kind is BoundaryKind.OUTER and self.action == "Bounce":
            raise ValueError("Reflecting boundary cannot be an exit")
        object.__setattr__(self, "absorbing", boolean(self.absorbing))
        if self.absorbing and (self.kind is BoundaryKind.OUTER or self.action == "Bounce"):
            raise ValueError("Exit or reflection cannot imply absorption")
        if self.kind is BoundaryKind.UNKNOWN:
            raise ValueError("Specify boundary type for named wall")
        object.__setattr__(self, "target", boundary_key(self.target))


def _binding(source, native_ids, epoch_s, walls):
    numbers = ids(native_ids).tolist()
    if (len(numbers) != len(source.particle_id) or not numbers or len(set(numbers)) != len(numbers)
            or min(numbers) < 1 or max(numbers) >= 2**53):
        raise ValueError("Specify unique exactly representable pidx for each birth")
    if np.any(source.time_s != source.time_s[0]):
        raise ValueError("Terminal extraction requires a fixed simultaneous population")
    faces = [f for w in walls for f in w.faces]
    if len(set(faces)) != len(faces) or len({w.tag for w in walls}) != len(walls):
        raise ValueError("Duplicate wall node or boundary binding")
    payload = (source.birth_digest, numbers, real64(epoch_s), [asdict(w) for w in walls])
    return numbers, sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()


def _blocks(numbers):
    # A bit per native slot. Keep 48 exact bits below double's 53-bit integer limit.
    return sorted({1 + (i-1)//48*48 for i in numbers})


def _disappearances(cells, numbers, walls):
    """Match exact native slots recorded at a wall, independent of output times."""
    hits = {}
    for wall, face, count, *slots in cells:
        if (type(wall) is not int or not 1 <= wall <= len(walls)
                or walls[wall-1].action != "Disappear" or type(face) is not int
                or face not in walls[wall-1].faces or type(count) is not int
                or not slots or count != len(slots)):
            raise ValueError("COMSOL disappearance wall or hit count mismatch")
        for slot in slots:
            if type(slot) is not int or slot in hits:
                raise ValueError("Invalid disappearing particle ID or duplicate hit")
            hits[slot] = wall
    if hits.keys() - set(numbers):
        raise ValueError("Wall pidx outside population")
    return hits


def terminal_request(inputs, bin_dir, bytecode, version, input_model, source, *, operation, native_ids,
                     epoch_s, walls, component, physics_id, solution, dataset, study=None, step=None,
                     space_bytes=None):
    """Bind one explicit native operation. Only solve instruments a model."""
    walls = tuple(walls)
    numbers, binding = _binding(source, native_ids, epoch_s, walls)
    if operation not in ("solve", "read") or Path(bytecode).stem != "TerminalRun":
        raise ValueError("Select solve or read for TerminalRun")
    settings = dict(operation="particle-"+operation, binding=binding, walls=len(walls),
                    component=_tag(component), physics_id=_tag(physics_id),
                    solution=_tag(solution), dataset=_tag(dataset))
    if operation == "solve":
        settings.update(study=_tag(study), step=_tag(step))
    if any(w.action == "Disappear" for w in walls):
        idx = f"{physics_id}.pidx"
        blocks = _blocks(numbers)
        settings["blocks"] = " ".join(map(str, blocks))
        for start in blocks:
            settings[f"mask{start}"] = f"if({idx}>={start}&&{idx}<={start+47},2^({idx}-{start}),0)"
    for i, wall in enumerate(walls, 1):
        label = f"{i}  {wall.kind.value}  {' / '.join(wall.target)}  {wall.action}"
        settings[f"label{i}"] = b64encode(label.encode()).decode()
        settings[f"wall{i}"] = ",".join((wall.tag, wall.action, *map(str, wall.faces)))
    return _model_request(inputs, bin_dir, bytecode, version, operation=settings["operation"],
                          parameters=settings, build=partial(_batch, settings=settings),
                          input_model=input_model, space_bytes=space_bytes)


_STATUS = {1: ParticleStatus.ACTIVE, 2: ParticleStatus.FROZEN, 3: ParticleStatus.STUCK,
           4: ParticleStatus.DISAPPEARED}
_ACTION = {"Freeze": 2, "Stick": 3, "Disappear": 4}


def _end(pid, row, walls, epoch, first, final, disappeared_at, *, complete=False):
    fs, st = row[7:9]
    if fs not in _STATUS:
        raise ValueError("Missing COMSOL terminal ID or unreleased parent")
    status = _STATUS[fs]
    stop = final if fs == 1 else real64(st)
    if not first <= stop <= final:
        raise ValueError("Stop time outside solution interval")
    # A stuck particle can move with the wall. Its final position need not be the point of impact.
    last = State(epoch+stop, row[1:4], row[4:7]) if fs in (1, 2) else None
    reason = StopReason.DURATION if fs == 1 else StopReason.UNKNOWN
    boundary = loss = None
    if walls:
        index, hit = row[11:]
        if disappeared_at is not None:
            if fs != 4 or (index, hit) not in ((None, None), (disappeared_at, stop)):
                raise ValueError("Disappearance wall conflicts with terminal state")
            index, hit = disappeared_at, stop
        if index not in (0, None):
            if index != int(index) or not 1 <= index <= len(walls):
                raise ValueError("Unknown wall ID")
            wall = walls[int(index)-1]
            hit = real64(hit)
            reflected = wall.action == "Bounce"
            if not first <= hit <= stop or (not reflected and (fs != _ACTION[wall.action] or hit != stop)):
                raise ValueError("Wall event conflicts with native state or time")
            boundary = BoundaryEvent(epoch+hit, wall.kind, Attribution.SELECTION, wall.target, reflected)
            if not reflected:
                reason = StopReason.DOMAIN_EXIT if wall.kind is BoundaryKind.OUTER else StopReason.CONTACT
                if wall.absorbing:
                    loss = Loss.ABSORBED
        elif (index, hit) not in ((0, 0), (None, None)):
            raise ValueError("Unpaired wall event ID and time")
    return TrackEnd(pid, reason, complete=complete, status=status, stop_s=epoch+stop,
                    last=last, boundary=boundary, loss=loss)


def _check_birth(born, source):
    species = source.species.mass_kg, source.species.charge_c/ELEMENTARY_CHARGE_C
    if not np.allclose(np.array([r[9:11] for r in born], dtype=float), species, rtol=2e-14, atol=0):
        raise ValueError("COMSOL birth mass or charge mismatch, check native properties and units")
    for lo, hi, values, tol in ((1, 4, source.position_m, 1e-12), (4, 7, source.velocity_m_s, 1e-8)):
        observed = np.array([r[lo:hi] for r in born], dtype=float)
        mismatch = ~np.isclose(observed, values, atol=tol, rtol=0).all(axis=1)
        if mismatch.any():
            i = int(np.flatnonzero(mismatch)[0])
            raise ValueError(f"COMSOL birth state mismatch at ID {source.particle_id[i]}")


def read_terminal(path, source, *, native_ids, epoch_s, walls):
    """Read the two-frame extraction offline. pidx is a join key, never the scientific ID."""
    walls, epoch = tuple(walls), real64(epoch_s)
    numbers, binding = _binding(source, native_ids, epoch, walls)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    first, final = real64(data["first_s"]), real64(data["last_s"])
    if (binding != data["binding"] or epoch+first != source.time_s[0]
            or not epoch+first < epoch+final):
        raise ValueError("Termination inconsistent with population, wall or clock")

    def ordered(frame):
        by_id = {row[0]: row for row in frame}
        if (len(by_id) != len(frame) or by_id.keys() != set(numbers)
                or any(len(row) != (13 if walls else 11) for row in frame)):
            raise ValueError("Native pidx or column coverage mismatch")
        return [by_id[i] for i in numbers]

    born, end = map(ordered, data["frames"])
    _check_birth(born, source)
    hits = _disappearances(data.get("disappear", ()), numbers, walls)
    ends = tuple(_end(pid, row, walls, epoch, first, final, hits.get(row[0]))
                 for pid, row in zip(source.particle_id, end, strict=True))
    return Observation.from_ends(source, ends, method="comsol_particle_status_v2")
