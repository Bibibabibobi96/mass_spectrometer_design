"""Bind an explicit COMSOL wall layout to a fixed release. No implicit solve or fallback."""

from base64 import b64encode
from dataclasses import asdict, dataclass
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
from .batch import _batch, batch_key


def _tag(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise ValueError("COMSOL 标记无效")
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
            raise ValueError("壁面编号须唯一且为正")
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "kind", BoundaryKind(self.kind))
        if self.action not in ("Freeze", "Stick", "Disappear", "Bounce"):
            raise ValueError("未支持的壁面条件")
        if self.kind is BoundaryKind.OUTER and self.action == "Bounce":
            raise ValueError("反射边界不能声明为出口")
        object.__setattr__(self, "absorbing", boolean(self.absorbing))
        if self.absorbing and (self.kind is BoundaryKind.OUTER or self.action == "Bounce"):
            raise ValueError("出口或反射不能声明吸收")
        if self.kind is BoundaryKind.UNKNOWN:
            raise ValueError("具名壁面须指定边界种类")
        object.__setattr__(self, "target", boundary_key(self.target))


def _binding(source, native_ids, epoch_s, walls):
    numbers = ids(native_ids).tolist()
    if (len(numbers) != len(source.particle_id) or not numbers or len(set(numbers)) != len(numbers)
            or min(numbers) < 1 or max(numbers) >= 2**53):
        raise ValueError("须给出出生行对应的唯一、可精确读回的原生 pidx")
    if np.any(source.time_s != source.time_s[0]):
        raise ValueError("当前终态提取仅支持同刻出生的固定母群")
    faces = [f for w in walls for f in w.faces]
    if len(set(faces)) != len(faces) or len({w.tag for w in walls}) != len(walls):
        raise ValueError("壁面节点和边界编号不可重复绑定")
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
            raise ValueError("COMSOL 消失壁面或命中计数不符")
        for slot in slots:
            if type(slot) is not int or slot in hits:
                raise ValueError("消失粒子编号无效或重复命中")
            hits[slot] = wall
    if hits.keys() - set(numbers):
        raise ValueError("壁面含母群外的 pidx")
    return hits


def terminal_request(run, bin_dir, bytecode, version, input_model, source, *, operation, native_ids,
                     epoch_s, walls, component, physics_id, solution, dataset, study=None, step=None):
    """Return a key and command for Run.native(operation, ...). Only solve instruments a model."""
    walls = tuple(walls)
    numbers, binding = _binding(source, native_ids, epoch_s, walls)
    if operation not in ("solve", "read") or Path(bytecode).stem != "TerminalRun":
        raise ValueError("须显式选择 TerminalRun 的 solve 或 read")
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
    stamp = run.fingerprint(input_model)
    key = batch_key(bin_dir, bytecode, version, settings["operation"], settings, input_identity=stamp)
    result = "particles.mph" if operation == "solve" else "terminal.json"

    def prepare(work):
        return _batch(bin_dir, bytecode, work, settings=settings, result=result, input_model=input_model,
                      input_identity=stamp, fingerprint_model=run.fingerprint).argv

    def validate(work):
        if not (work/result).is_file() or "MSDESIGN_COMSOL_COMPLETE" not in (
                work/"process.log").read_text(errors="replace"):
            raise ValueError("COMSOL 未完成终态请求")

    return key, prepare, validate



_STATUS = {1: ParticleStatus.ACTIVE, 2: ParticleStatus.FROZEN, 3: ParticleStatus.STUCK,
           4: ParticleStatus.DISAPPEARED}
_ACTION = {"Freeze": 2, "Stick": 3, "Disappear": 4}


def _end(pid, row, walls, epoch, first, final, disappeared_at):
    fs, st = row[7:9]
    if fs not in _STATUS:
        raise ValueError("COMSOL 终态编号缺失或母粒子尚未释放")
    status = _STATUS[fs]
    stop = final if fs == 1 else real64(st)
    if not first <= stop <= final:
        raise ValueError("停止时刻在求解区间之外")
    # A stuck particle can move with the wall. Its final position need not be the point of impact.
    last = State(epoch+stop, row[1:4], row[4:7]) if fs in (1, 2) else None
    reason = StopReason.DURATION if fs == 1 else StopReason.UNKNOWN
    boundary = loss = None
    if walls:
        index, hit = row[11:]
        if disappeared_at is not None:
            if fs != 4 or (index, hit) not in ((None, None), (disappeared_at, stop)):
                raise ValueError("消失壁面与原生终态冲突")
            index, hit = disappeared_at, stop
        if index not in (0, None):
            if index != int(index) or not 1 <= index <= len(walls):
                raise ValueError("未知壁面编号")
            wall = walls[int(index)-1]
            hit = real64(hit)
            reflected = wall.action == "Bounce"
            if not first <= hit <= stop or (not reflected and (fs != _ACTION[wall.action] or hit != stop)):
                raise ValueError("壁面事件与原生状态或时刻冲突")
            boundary = BoundaryEvent(epoch+hit, wall.kind, Attribution.SELECTION, wall.target, reflected)
            if not reflected:
                reason = StopReason.DOMAIN_EXIT if wall.kind is BoundaryKind.OUTER else StopReason.CONTACT
                if wall.absorbing:
                    loss = Loss.ABSORBED
        elif (index, hit) not in ((0, 0), (None, None)):
            raise ValueError("壁面事件编号与时刻不成对")
    return TrackEnd(pid, reason, complete=False, status=status, stop_s=epoch+stop,
                    last=last, boundary=boundary, loss=loss)


def read_terminal(path, source, *, native_ids, epoch_s, walls):
    """Read the two-frame extraction offline. pidx is a join key, never the scientific ID."""
    walls, epoch = tuple(walls), real64(epoch_s)
    numbers, binding = _binding(source, native_ids, epoch, walls)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    first, final = real64(data["first_s"]), real64(data["last_s"])
    if (binding != data["binding"] or epoch+first != source.time_s[0]
            or not epoch+first < epoch+final):
        raise ValueError("终态与原母群、壁面或时钟不符")

    def ordered(frame):
        by_id = {row[0]: row for row in frame}
        if (len(by_id) != len(frame) or by_id.keys() != set(numbers)
                or any(len(row) != (13 if walls else 11) for row in frame)):
            raise ValueError("原生 pidx 或列覆盖不符")
        return [by_id[i] for i in numbers]

    born, end = map(ordered, data["frames"])
    species = source.species.mass_kg, source.species.charge_c/ELEMENTARY_CHARGE_C
    if not np.allclose(np.array([r[9:11] for r in born], dtype=float), species, rtol=2e-14, atol=0):
        raise ValueError("COMSOL 出生质量或电荷与母群不符，请核对原生粒子属性与单位")
    for lo, hi, values, tol in ((1, 4, source.position_m, 1e-12), (4, 7, source.velocity_m_s, 1e-8)):
        if not np.allclose(np.array([r[lo:hi] for r in born], dtype=float), values, atol=tol, rtol=0):
            raise ValueError("COMSOL 出生状态与母群不符")
    hits = _disappearances(data.get("disappear", ()), numbers, walls)
    ends = tuple(_end(pid, row, walls, epoch, first, final, hits.get(row[0]))
                 for pid, row in zip(source.particle_id, end, strict=True))
    return Observation.from_ends(source, ends, method="comsol_particle_status_v2")
