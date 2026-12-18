"""Prescribed neutral environments in the experiment frame."""

from dataclasses import dataclass, replace
from math import hypot

import numpy as np

from ..geometry.placement import Placement
from ..geometry.shapes import ObservationPlane, box_faces, cylinder_faces
from ..physics.gas import Gas
from ..physics.quantities import array64, immutable, real64
from .grid import nodes_at
from .query import FieldStatus, GasSample, Region, regions_of, sample_regions


@dataclass(frozen=True)
class GasField:
    """Explicit coverage priority. A valid sample, including vacuum, owns its point."""

    regions: tuple[Region, ...]
    breaks_s: tuple[float, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "regions", regions_of(self))
        object.__setattr__(self, "breaks_s", tuple(sorted(set(map(real64, self.breaks_s)))))

    def sample(self, position_m, time_s):
        result = sample_regions(self.regions, position_m, time_s, GasSample)
        if type(result) is not GasSample:
            raise TypeError("气体查询需要 GasSample")
        return result

    @classmethod
    def uniform(cls, gases, *, faces=(), solids=(), zone=None):
        """A tuple of constituents, explicitly () for vacuum."""
        state = GasSample(FieldStatus.VALID, gases, zone)
        return cls((Region(faces, lambda p, t: state, solids),))

    @classmethod
    def priority(cls, *fields):
        return cls(tuple(r for f in fields for r in f.regions), tuple(t for f in fields for t in f.breaks_s))

    @classmethod
    def grid(cls, name, species, axes_m, values, *, placement=Placement(), solids=()):
        """Local xyz or axisymmetric rz about +z. Nodes hold n, T and local velocity components."""
        axes = tuple(immutable(array64(a)) for a in axes_m)
        dim = len(axes)
        if dim not in (2, 3) or any(a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0) for a in axes):
            raise ValueError("需递增的 r,z 或 x,y,z 轴")
        if dim == 2 and axes[0][0] != 0:
            raise ValueError("轴对称网格须从轴线起算")
        species = tuple(species)
        if not species:
            raise ValueError("需明确每列气体物种")
        GasSample(FieldStatus.VALID, tuple(Gas(s, 0., 0.) for s in species))
        data = immutable(array64(values, allow_missing=True))
        if (data.shape != (*map(len, axes), len(species), 2+dim)
                or np.isinf(data).any() or np.any(data[..., :2] < 0)):
            raise ValueError("各网格点须按组分给出数密度、温度和流速，缺测用 NaN")
        if dim == 2 and np.any(np.nan_to_num(data[0, ..., 2]) != 0):
            raise ValueError("轴线上径向速度必须为零")

        def read(p, t):
            xyz = placement.local_position(p)
            if dim == 2:
                x, y, z = xyz
                r = hypot(x, y)
            scale = np.linalg.norm(p) + np.linalg.norm(placement.translation_m)
            nodes = nodes_at(axes, xyz if dim == 3 else (r, z), scale)
            if not nodes:
                return GasSample(FieldStatus.OUTSIDE)
            rows = sum(w*data[i] for i, w in nodes)
            if np.isnan(rows).any():
                return GasSample(FieldStatus.MISSING)
            gases = []
            for s, (n, temp, *v) in zip(species, rows, strict=True):
                if dim == 2:
                    vr, vz = v
                    v = (vr*x/r, vr*y/r, vz) if r else (0., 0., vz)
                gases.append(Gas(s, n, temp, placement.vector(v)))
            return GasSample(FieldStatus.VALID, gases, name)

        if dim == 2:
            _, z = axes
            base = ObservationPlane.axial("axis", z[0], radius_m=axes[0][-1]).placed(placement, instance=name)
            faces = cylinder_faces(base, z[-1]-z[0])
        else:
            faces = tuple(box_faces(axes, placement, name))

        def cut(i, j):
            a = axes[i][j]
            if dim == 2 and i == 0:
                return cylinder_faces(replace(base, radius_m=a), z[-1]-z[0])[2]
            normal = np.eye(3)[i if dim == 3 else 2]
            face = ObservationPlane(f"cut{i}-{j}", a*normal, normal=normal)
            return face.placed(placement, instance=name)

        partitions = [tuple(cut(i, j) for j in range(1, len(axis)-1)) for i, axis in enumerate(axes)]

        def cuts(point):
            # Even valid, finite data may hide a thin jet between all trial stages.
            # Neighbours on both sides also cover a turn or roundoff at a node.
            x, y, z = placement.local_position(point)
            position = (x, y, z) if dim == 3 else (hypot(x, y), z)
            near = []
            for axis, coord, walls in zip(axes, position, partitions, strict=True):
                k = np.searchsorted(axis[1:-1], coord)
                near.extend(walls[max(0, k-2):k+2])
            return tuple(near)

        installed = tuple(body.placed(placement) for body in solids)
        return cls((Region(faces, read, installed, cuts),))
