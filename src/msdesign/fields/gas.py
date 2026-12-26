"""Prescribed neutral environments in the experiment frame."""

from dataclasses import dataclass, replace
from math import hypot

import numpy as np

from ..geometry.placement import Placement, projection_roundoff, unit_vector
from ..geometry.shapes import ObservationPlane, box_faces, cylinder_faces
from ..physics.gas import Gas
from ..physics.quantities import array64, immutable, real64
from .grid import nodes_at
from .query import Region, regions_of, sample_regions
from .samples import FieldStatus, GasSample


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
            raise TypeError("Gas query requires GasSample")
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
            raise ValueError("Expected increasing r,z or x,y,z axes")
        if dim == 2 and axes[0][0] != 0:
            raise ValueError("Axisymmetric grid must start on axis")
        species = tuple(species)
        if not species:
            raise ValueError("Specify species per gas column")
        GasSample(FieldStatus.VALID, tuple(Gas(s, 0., 0.) for s in species))
        data = immutable(array64(values, allow_missing=True))
        if (data.shape != (*map(len, axes), len(species), 2+dim)
                or np.any(data[..., :2] < 0)):
            raise ValueError("Specify density, temperature and velocity per node and species, NaN for missing")
        if dim == 2 and np.any(np.nan_to_num(data[0, ..., 2]) != 0):
            raise ValueError("Radial velocity must vanish on axis")

        def read(p, t):
            xyz = placement.local_position(p)
            error = placement.local_roundoff_m(p)
            if dim == 2:
                x, y, z = xyz
                r = hypot(x, y)
                error = (hypot(*error[:2]), error[2])
            nodes = nodes_at(axes, xyz if dim == 3 else (r, z), error)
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


_LAB_AXES = {"x": (1., 0., 0.), "y": (0., 1., 0.), "z": (0., 0., 1.)}


@dataclass(frozen=True)
class AxialGas:
    """Isothermal profile over n dot position in the experiment frame."""

    axis: str | tuple[float, float, float]
    knots_m: tuple[float, ...]
    states: tuple[Gas, ...]
    interpolation: str

    def __post_init__(self):
        knots = tuple(map(real64, self.knots_m))
        states = tuple(self.states)
        if isinstance(self.axis, str):
            if self.axis not in _LAB_AXES:
                raise ValueError("Specify x, y, z or a unit gas direction")
        else:
            n = unit_vector(self.axis)
            object.__setattr__(self, "axis", next((k for k, v in _LAB_AXES.items() if v == n), n))
        if (self.interpolation not in ("step", "linear")
                or len(states) < 2 or len(states) != len(knots)+(self.interpolation == "step")
                or any(a >= b for a, b in zip(knots, knots[1:]))
                or any(type(g) is not Gas or g.species != states[0].species
                       or g.temperature_k != states[0].temperature_k for g in states)):
            raise ValueError("Specify same isothermal gas along lab axis with step boundaries or increasing linear nodes")
        object.__setattr__(self, "knots_m", knots)
        object.__setattr__(self, "states", states)

    @property
    def normal(self):
        return _LAB_AXES.get(self.axis, self.axis)

    def plane_center_m(self, coordinate_m):
        """Nearest point of n dot position = coordinate to the lab origin."""
        n = np.asarray(self.normal)
        return real64(coordinate_m)*n/(n @ n)

    def at(self, coordinate_m):
        x = real64(coordinate_m)
        i = int(np.searchsorted(self.knots_m, x, side="right"))
        if self.interpolation == "step":
            while i < len(self.knots_m):
                edge = self.knots_m[i]
                if edge-x > projection_roundoff((x,), (1.,), (edge,)):
                    break
                i += 1
            return self.states[i]
        if i == 0 or i == len(self.states):
            return self.states[0 if not i else -1]
        a, b = self.states[i-1:i+1]
        left, right = self.knots_m[i-1:i+1]
        w = (x-left)/(right-left)
        return replace(a, density_m3=(1-w)*a.density_m3+w*b.density_m3,
                       velocity_m_s=tuple((1-w)*u+w*v for u, v in zip(a.velocity_m_s, b.velocity_m_s)))

    def field(self):
        normal = np.asarray(self.normal)
        cuts = tuple(ObservationPlane(f"gas{i}", self.plane_center_m(x), normal=-normal)
                     for i, x in enumerate(self.knots_m))
        if self.interpolation == "linear":
            def read(p, t):
                return GasSample(FieldStatus.VALID, (self.at(normal @ p),))
            return GasField((Region((), read, cuts=cuts),))
        # Descending priority keeps the one-sided limits separate during integration.
        regions = [GasField.uniform((g,), faces=(cut,)) for cut, g in zip(cuts, self.states[1:])]
        return GasField.priority(*reversed(regions), GasField.uniform((self.states[0],)))
