"""Translate witnessed SIMION callbacks. A PA slot, voltage or nearest body is not an ID."""

import json
from pathlib import Path

import numpy as np

from ...physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C
from ...tracing.terminal import (Attribution, BoundaryEvent, BoundaryKind, ParticleStatus, State,
                                 StopReason, TrackEnd)
from ..desktop import file_stamp
from .inputs import pa_header


class _ContactGrid:
    """Resolve contact against the labelled electrodes of the actual native slot."""

    def __init__(self, config, data):
        self.config = config
        self.shape = np.array(data["shape"], dtype=int)
        self.pitch = np.array(data["pitch_mm"])*1e-3
        self.step = self.pitch*config.get("scale", 1.)
        self.origin = np.array(self.config["origin_m"])
        if any(x.shape != (3,) for x in (self.shape, self.pitch, self.origin)) or (
                np.any(self.shape < 2) or not np.all(np.isfinite(self.origin+self.step) & (self.step > 0))):
            raise ValueError("SIMION 需要三维直角坐标阵列")
        self.nodes = None

    def _labels(self):
        path = Path(self.config["labels"])
        if file_stamp(path) != self.config["stamp"]:
            raise ValueError("原始电极编号阵列已变化")
        with path.open("rb") as stream:
            sym, maximum, nx, ny, nz, flags, pitch = pa_header(stream)
            offset = stream.tell()
        if ((sym,nx,ny,nz) != (1,*self.shape) or flags & 7 or not 0 < maximum < np.inf
                or not np.allclose(pitch, self.pitch*1000, rtol=0, atol=1e-12)):
            raise ValueError("编号阵列与工作台不符")
        self.maximum = maximum
        self.nodes = np.memmap(path, dtype="<f8", mode="r", offset=offset, shape=(nx,ny,nz), order="F")

    def contact(self, time, point):
        if "owners" not in self.config:
            return BoundaryEvent(time, BoundaryKind.UNKNOWN, Attribution.UNKNOWN)
        if self.nodes is None:
            self._labels()
        # Query only the touching cells. Never rank candidates by distance.
        q = (point-self.origin)/self.step
        low = np.maximum(0, np.floor(q-1e-8).astype(int))
        high = np.minimum(self.shape, np.ceil(q+1e-8).astype(int)+1)
        if np.any(high <= low):
            return BoundaryEvent(time, BoundaryKind.UNKNOWN, Attribution.UNKNOWN)
        block = self.nodes[tuple(map(slice, low, high))]
        keys = set()
        for delta in np.argwhere(block > self.maximum):
            label = block[tuple(delta)]-2*self.maximum
            node = delta+low
            xyz = node*self.pitch
            matches = set()
            for group, instance, body, kind, a, b, *occupied in self.config["owners"]:
                if label != group or np.any(xyz < a-self.pitch) or np.any(xyz > b+self.pitch):
                    continue
                if occupied:
                    boxes = np.asarray(occupied[0])
                    if not np.any(np.all((node >= boxes[:, :3]) & (node <= boxes[:, 3:]), axis=1)):
                        continue
                matches.add((instance, body, kind))
            if not matches:
                return BoundaryEvent(time, BoundaryKind.UNKNOWN, Attribution.UNKNOWN)
            keys.update(matches)
        if len(keys) == 1:
            instance, body, kind = keys.pop()
            return BoundaryEvent(time, kind, Attribution.GRID, (instance, body))
        basis = Attribution.AMBIGUOUS if keys else Attribution.UNKNOWN
        return BoundaryEvent(time, BoundaryKind.UNKNOWN, basis)

class TerminalEvidence:
    def __init__(self, path, header, source):
        self.config = json.loads(header.removeprefix("-- msdesign terminal "))
        data = json.loads(path.read_text(encoding="ascii"))
        if self.config.get("hs1") != data.get("hs1"):
            raise ValueError("实际 HS1 参数与本次请求不符")
        count = len(source.particle_id)
        self.ends = {row[0]: row[1:4] for row in data["ends"]}
        if (len(data["ends"]) != count or any(type(i) is not int for i in self.ends)
                or self.ends.keys() != set(range(1, count+1))):
            raise ValueError("SIMION 终态须覆盖每个原生槽位恰好一次")
        if self.config.get("native_births"):
            for i, _, _, _, birth, mass, charge in data["ends"]:
                expected = (source.time_s[i-1]*1e6, source.species.mass_kg/ATOMIC_MASS_KG,
                            source.species.charge_c/ELEMENTARY_CHARGE_C)
                if not np.allclose((birth, mass, charge), expected, atol=0., rtol=2e-14):
                    raise ValueError("SIMION 实际出生时钟、质量或电荷与母群不同")
        self.grids = (tuple(_ContactGrid(row, row) for row in self.config["windows"])
                      if "windows" in self.config else (_ContactGrid(self.config, data),))
        grid = self.grids[0]
        extent = (grid.shape-1)*grid.step
        self.upper = grid.origin+extent
        self.lower = grid.origin-np.where(data.get("mirror", [False]*3), extent, 0.)
        self.workbench = None
        if "workbench_mm" in data:
            box = np.asarray(data["workbench_mm"], dtype=float)*1e-3
            if box.shape != (2,3) or not np.isfinite(box).all() or np.any(box[0] >= box[1]):
                raise ValueError("SIMION 工作台范围无效")
            self.workbench = box
            if "windows" in self.config:
                self.lower, self.upper = box

    def contact(self, instance, time, point):
        if not 1 <= instance <= len(self.grids):
            raise ValueError("碰撞缺少实际原生实例")
        return self.grids[instance-1].contact(time, point)

    def workbench_exit(self, time, point, velocity, dt):
        # -3 proves termination. Only identify a side within the last attempted
        # step's outward travel. Do not append the rejected step to the track.
        if self.workbench is None:
            return None
        sides = []
        for bound, sign, direction in zip(self.workbench, "-+", (-1, 1)):
            speed = direction*velocity
            distance = direction*(bound-point)
            for j in np.flatnonzero((speed > 0) & (distance >= -1e-15) & (distance <= speed*dt+1e-15)):
                sides.append("xyz"[j]+sign)
        if len(sides) == 1:
            return BoundaryEvent(time, BoundaryKind.OUTER, Attribution.DOMAIN, ("workbench", sides[0]))
        return BoundaryEvent(time, BoundaryKind.OUTER, Attribution.AMBIGUOUS if sides else Attribution.UNKNOWN)

    def exit(self, times, points):
        """Last inside-to-outside crossing of this PA, interpolated from accepted steps."""
        inside = np.flatnonzero(np.all((points >= self.lower) & (points <= self.upper), axis=1))
        if not len(inside) or inside[-1] == len(points)-1:
            return None
        i = inside[-1]
        a, b = points[i:i+2]
        fractions = [(float((bound[j]-a[j])/(b[j]-a[j])), "xyz"[j]+sign)
                     for bound, sign, mask in ((self.upper, "+", b > self.upper), (self.lower, "-", b < self.lower))
                     for j in np.flatnonzero(mask)]
        f, face = min(fractions)
        time = times[i]+f*(times[i+1]-times[i])
        if sum(abs(v-f) < 1e-9 for v, _ in fractions) != 1:
            return BoundaryEvent(time, BoundaryKind.OUTER, Attribution.AMBIGUOUS)
        return BoundaryEvent(time, BoundaryKind.OUTER, Attribution.DOMAIN, ("pa", face))


def terminal(evidence, i, pid, endpoint, times, points, tof_us, velocity):
    kind, instance, splat, rollback, attempted_us = endpoint
    status, boundary, reason = ParticleStatus.UNKNOWN, None, StopReason.UNKNOWN
    if evidence:
        t, slot, code = evidence.ends[i+1]
        if t != tof_us or slot != instance or (code is not None and kind != "duration" and code != splat):
            raise ValueError("原生终止与逐步回调不符")
    if kind == "duration":
        reason = StopReason.DURATION
        if evidence and not rollback:
            if splat != 0 or not np.isclose(tof_us*1e-6, evidence.config["duration_s"], atol=0, rtol=2e-12):
                raise ValueError("原生截止证据不符")
            status = ParticleStatus.ACTIVE
            if instance == 0:
                boundary = evidence.exit(times, points)
    elif splat == -1 and instance > 0:
        reason, status = StopReason.CONTACT, ParticleStatus.STOPPED
        boundary = (evidence.contact(instance, times[-1], points[-1]) if evidence
                    else BoundaryEvent(times[-1], BoundaryKind.UNKNOWN, Attribution.UNKNOWN))
    elif splat == -3:
        reason, status = StopReason.DOMAIN_EXIT, ParticleStatus.STOPPED
        if evidence:
            boundary = evidence.workbench_exit(times[-1], points[-1], velocity, (attempted_us-tof_us)*1e-6)
    return TrackEnd(pid, reason, complete=True, status=status, boundary=boundary,
                    last=State(times[-1], points[-1], velocity), stop_s=None if rollback else times[-1])
