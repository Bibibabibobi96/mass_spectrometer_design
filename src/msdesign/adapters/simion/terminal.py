"""Translate witnessed SIMION callbacks. A PA slot, voltage or nearest body is not an ID."""

import json
from pathlib import Path

import numpy as np

from ...physics.quantities import immutable, integer
from ...physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C
from ...tracing.terminal import (Attribution, BoundaryEvent, BoundaryKind, ParticleStatus, State,
                                 StopReason, TrackEnd)
from ..desktop import file_stamp
from .inputs import pa_header, selected_window


def voltage_nodes(path, meta):
    """One witnessed PA# electrode node per adjustable number, in PA coordinates."""
    data = dict(meta, pitch_mm=np.multiply(meta["pitch_m"], 1e3), mirror=[meta.get("mirror_x", False), False, False])
    grid = _ContactGrid(dict(data, labels=path, stamp=file_stamp(path)), data)
    grid._labels()
    result = {}
    for label, _, _, _, a, b, *_ in meta["owners"]:
        if label in result:
            continue
        x, y, z = np.maximum(0, np.floor(a/grid.pitch).astype(int))
        u, v, w = np.minimum(grid.shape, np.ceil(b/grid.pitch).astype(int)+1)
        if x >= u or y >= v:
            continue
        for k in range(z, w):
            found = grid.nodes[x:u, y:v, k] == 2*grid.maximum+label
            if found.any():
                i, j = np.unravel_index(found.argmax(), found.shape)
                result[label] = x+i, y+j, k
                break
    if set(result) != set(range(1, len(meta["groups"])+1)):
        raise ValueError("Missing static voltage reference nodes in numbered array")
    return result


class _ContactGrid:
    """Resolve contact against the labelled electrodes of the actual native slot."""

    def __init__(self, config, data):
        self.config = config
        self.shape = np.array(data["shape"], dtype=int)
        self.pitch = np.array(data["pitch_mm"])*1e-3
        self.step = self.pitch*config.get("scale", 1.)
        self.origin = np.array(self.config["origin_m"])
        self.mirror_x = config.get("mirror_x", False)
        if "owners" in config and data.get("mirror", [False]*3) != [self.mirror_x, False, False]:
            raise ValueError("Workbench mirror flags differ from contact geometry")
        if any(x.shape != (3,) for x in (self.shape, self.pitch, self.origin)) or (
                np.any(self.shape < 2) or not np.all(np.isfinite(self.origin+self.step) & (self.step > 0))):
            raise ValueError("SIMION requires 3D Cartesian array")
        self.nodes = None

    def label_path(self):
        if not self.config.get("owners") or "labels" not in self.config:
            raise ValueError("Missing numbered electrode owners")
        path = Path(self.config["labels"])
        if file_stamp(path) != self.config["stamp"]:
            raise ValueError("Original numbered array changed")
        return path

    def _labels(self):
        path = self.label_path()
        with path.open("rb") as stream:
            sym, maximum, nx, ny, nz, flags, pitch = pa_header(stream)
            offset = stream.tell()
        if ((sym,nx,ny,nz) != (1,*self.shape) or flags & 7 != self.mirror_x or not 0 < maximum < np.inf
                or not np.allclose(pitch, self.pitch*1000, rtol=0, atol=1e-12)):
            raise ValueError("Numbered array differs from workbench")
        self.maximum = maximum
        self.nodes = np.memmap(path, dtype="<f8", mode="r", offset=offset, shape=(nx,ny,nz), order="F")

    def occupied(self, xyz):
        # The labelled PA still includes full sheets. Fly retains only the rims.
        sheets = [r[0] for r in self.config["owners"] if r[3] == "transparent"]
        if sheets:
            labels = self.nodes[tuple(xyz.T)]-2*self.maximum
            inside = np.all((xyz[:, :2] > 0) & (xyz[:, :2] < self.shape[:2]-1), axis=1)
            return xyz[~(inside & np.isin(labels, sheets))]
        return xyz

    def touching(self, point):
        if self.nodes is None:
            self._labels()
        # Query only the touching cells. Never rank candidates by distance.
        q = (point-self.origin)/self.step
        if self.mirror_x:
            q[0] = abs(q[0])
        low = np.maximum(0, np.floor(q-1e-8).astype(int))
        high = np.minimum(self.shape, np.ceil(q+1e-8).astype(int)+1)
        if np.any(high <= low):
            return {}
        block = self.nodes[tuple(map(slice, low, high))]
        nodes = self.occupied(np.argwhere(block > self.maximum)+low)
        return {tuple(node): self.nodes[tuple(node)]-2*self.maximum for node in nodes}

    def contact(self, time, point):
        if "owners" not in self.config:
            return BoundaryEvent(time, BoundaryKind.UNKNOWN, Attribution.UNKNOWN)
        keys = set()
        for node, label in self.touching(point).items():
            xyz = node*self.pitch
            matches = set()
            for group, instance, body, kind, a, b, *occupied in self.config["owners"]:
                if label != group or np.any(xyz < a-self.pitch) or np.any(xyz > b+self.pitch):
                    continue
                if kind == "transparent":
                    kind = BoundaryKind.ELECTRODE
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
            raise ValueError("Actual HS1 parameters differ from request")
        count = len(source.particle_id)
        self.ends = {row[0]: row[1:4] for row in data["ends"]}
        if (len(data["ends"]) != count or any(type(i) is not int for i in self.ends)
                or self.ends.keys() != set(range(1, count+1))):
            raise ValueError("Expected one SIMION terminal per slot")
        self.births_us = source.time_s*1e6
        if self.config.get("native_births"):
            for i, _, _, _, birth, mass, charge in data["ends"]:
                expected = (source.time_s[i-1]*1e6, source.species.mass_kg/ATOMIC_MASS_KG,
                            source.species.charge_c/ELEMENTARY_CHARGE_C)
                if not np.allclose((birth, mass, charge), expected, atol=0., rtol=2e-14):
                    raise ValueError("SIMION birth clock, mass or charge differs from population")
                self.births_us[i-1] = birth
        self.grids = (tuple(_ContactGrid(row, row) for row in self.config["windows"])
                      if "windows" in self.config else (_ContactGrid(self.config, data),))
        self.field_slots = len(self.grids)
        self.grids += tuple(_ContactGrid(r, r) for r in self.config.get("collision", ()))
        grid = self.grids[0]
        extent = (grid.shape-1)*grid.step
        self.upper = grid.origin+extent
        self.lower = grid.origin-np.where(data.get("mirror", [False]*3), extent, 0.)
        self.workbench = None
        if "workbench_mm" in data:
            box = np.asarray(data["workbench_mm"], dtype=float)*1e-3
            if box.shape != (2,3) or not np.isfinite(box).all() or np.any(box[0] >= box[1]):
                raise ValueError("Invalid SIMION workbench bounds")
            self.workbench = box
            if "windows" in self.config:
                self.lower, self.upper = box

    def occupied_nodes(self, slot, axis, index):
        slot, axis, index = map(integer, (slot, axis, index))
        if not 1 <= slot <= len(self.grids) or not 0 <= axis < 3:
            raise ValueError("Specify native PA slot and axis")
        grid = self.grids[slot-1]
        if "labels" not in grid.config or not 0 <= index < grid.shape[axis]:
            raise ValueError("Slot lacks numbered array or layer out of bounds")
        grid._labels()
        plane = np.moveaxis(grid.nodes, axis, 0)[index]
        xyz = np.insert(np.argwhere(plane > grid.maximum), axis, index, axis=1)
        role = "field" if slot <= self.field_slots else "collision"
        return role if "collision" in self.config else "both", immutable(grid.origin+grid.occupied(xyz)*grid.step)

    def contact(self, instance, time, point):
        if not 1 <= instance <= len(self.grids):
            raise ValueError("Contact lacks actual native instance")
        if "collision" in self.config:
            if instance <= self.field_slots:
                raise ValueError("Unexpected field array contact in separate mode")
            # The accepted point can straddle a seam when a native trial is rolled back.
            rows = self.config["collision"]
            if selected_window(rows, point*1e3) is not rows[instance-1-self.field_slots]:
                return BoundaryEvent(time, BoundaryKind.UNKNOWN, Attribution.UNKNOWN)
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
        if t != tof_us or slot != instance or (code is not None and kind == "terminal" and code != splat):
            raise ValueError("Native termination differs from step callback")
    if kind == "controlled":
        hit = evidence.config["ballistic"][i] if evidence and "ballistic" in evidence.config else None
        if (not hit or splat or instance <= 0 or not np.isclose(tof_us*1e-6, hit[0], atol=0, rtol=2e-12)
                or not np.allclose(points[-1], hit[2], atol=1e-14, rtol=2e-12)):
            raise ValueError("Program stopped before predicted first contact")
        reason, status = StopReason.CONTACT, ParticleStatus.STOPPED
        boundary = BoundaryEvent(times[-1], BoundaryKind.ELECTRODE, Attribution.CONTROL, hit[1])
    elif kind == "duration":
        if evidence and "ballistic" in evidence.config and evidence.config["ballistic"][i]:
            raise ValueError("Ballistic contact control missing at deadline")
        reason = StopReason.DURATION
        if evidence and not rollback:
            duration = (evidence.config["stop_s"]*1e6-evidence.births_us[i] if "stop_s" in evidence.config
                        else evidence.config["duration_s"]*1e6)
            if splat != 0 or not np.isclose(tof_us, duration, atol=0, rtol=2e-12):
                raise ValueError("Native cutoff evidence mismatch")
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
