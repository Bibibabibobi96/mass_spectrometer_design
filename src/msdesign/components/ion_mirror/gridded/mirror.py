"""Local gridded mirror from the entrance mesh to the backplate."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ....fields.electric import AxialVoltages
from ....fields.drive import StaticDrive
from ....fields.wiring import Connection, Wiring
from ....geometry.electrodes import Body, Electrode, IdealGrid
from ....geometry.measurement import Section
from ....geometry.placement import Placement
from ....geometry.solids import Cylinder, bored
from ....geometry.extent import Extent
from ....fields.accuracy import Refinement, Resolution
from ....geometry.shapes import ObservationPlane
from ....geometry.stack import ring_sizes
from ....physics.quantities import integer, real64


@dataclass(frozen=True, kw_only=True)
class GriddedMirror:
    """Fixed dimensions and passive divider geometry, independent of endpoint voltages."""
    geometric_inputs_only = True
    suggested_metrics = (
        ("reflection", ("potential_drop", "turning_margin", "flight_time")),
    )

    @property
    def measurement_sites(self):
        return {"backplate": Section(Placement(translation_m=self.backplate.center_m), self.backplate.radius_m)}


    stages_m: tuple[float, ...]
    bore_radius_m: float | None = None
    ring_radius_m: float | None = None
    ring_thickness_m: float | None = None
    ring_counts: tuple[int, ...] | None = None
    ring_sizes_m: tuple[tuple[str, float | None, float | None], ...] = field(default=(), metadata={
        "advanced": True, "axis_names": lambda rows: (
            (name, ("name", "thickness", "bore_radius")) for name, _, _ in rows),
        "hint": 'Per ring ["stage1_ring_1", thickness, bore radius]. Use null to inherit.'})

    def __post_init__(self):
        for name in ("bore_radius_m", "ring_radius_m", "ring_thickness_m"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, real64(getattr(self, name)))
        stages = tuple(map(real64, self.stages_m))
        if not stages or min(stages) <= 0:
            raise ValueError("Specify positive stage lengths")
        object.__setattr__(self, "stages_m", stages)
        if self.ring_counts is not None:
            counts = tuple(map(integer, self.ring_counts))
            if len(counts) != len(stages) or min(counts) < 0:
                raise ValueError("Nonnegative integer ring count required per stage")
            object.__setattr__(self, "ring_counts", counts)

        if self.bore_radius_m is not None and self.bore_radius_m <= 0:
            raise ValueError("Aperture must be positive")
        radius, thickness = self.ring_radius_m, self.ring_thickness_m
        if radius is not None or thickness is not None or self.ring_counts is not None:
            if (radius is None or thickness is None or self.bore_radius_m is None
                    or radius <= self.bore_radius_m or thickness <= 0):
                raise ValueError("Solid mirror requires positive thickness and outer radius beyond aperture")
        sizes = ring_sizes(self.ring_sizes_m, (name for name, *_ in self._rings()), opening=real64)
        object.__setattr__(self, "ring_sizes_m", sizes)
        for _, stage, _, divisions, t, bore in self._sized_rings():
            if t >= stages[stage-1]/divisions or not 0 < bore < radius:
                raise ValueError("Ring thickness must be below spacing and bore inside outer radius")
        if any(a >= b for a, b in zip(self.edges_m, self.edges_m[1:])):
            raise ValueError("Mirror coordinates must increase strictly")

    @property
    def required_bores(self):
        return tuple(name for name, *_ in self._rings()) if self.ring_radius_m is not None else ()

    @cached_property
    def edges_m(self):
        edges = np.cumsum((0., *self.stages_m))
        return tuple(map(real64, edges))

    def static_drives(self, potentials_v):
        return {name: StaticDrive(v) for name, v in zip(self.endpoints, potentials_v, strict=True)}

    def axial_drives(self, drives):
        if drives.keys() != set(self.endpoints):
            raise ValueError("Specify exactly the mirror endpoint drives")
        return tuple(drives[name] for name in self.endpoints)

    def field(self, drives, *, upstream_m=0.) -> AxialVoltages:
        """Optionally include a specified equipotential approach, outside the mirror."""
        ordered = self.axial_drives(drives)
        length = real64(upstream_m)
        if length < 0:
            raise ValueError("Upstream length must be nonnegative")
        if length:
            return AxialVoltages((-length, *self.edges_m), (ordered[0], *ordered))
        return AxialVoltages(self.edges_m, ordered)

    @cached_property
    def planes(self) -> tuple[ObservationPlane, ...]:
        return tuple(ObservationPlane.axial(name, z, "mirror", radius_m=self.bore_radius_m)
                     for name, z in zip(("entrance", *self.endpoints[1:-1]), self.edges_m[:-1], strict=True))

    @property
    def backplate(self):
        return ObservationPlane.axial("backplate", self.edges_m[-1], "mirror", radius_m=self.ring_radius_m)

    @property
    def ideal_grids(self):
        names = self.endpoints[:-1]
        return tuple(IdealGrid(p, group) for p, group in zip(self.planes, names, strict=True))

    def _rings(self):
        for stage, count in enumerate(self.ring_counts or (), 1):
            for index in range(1, count+1):
                yield f"stage{stage}_ring_{index}", stage, index, count+1

    def _sized_rings(self):
        sizes = {name: (t, r) for name, t, r in self.ring_sizes_m}
        for name, stage, index, divisions in self._rings():
            t, r = sizes.get(name, (None, None))
            yield (name, stage, index, divisions, self.ring_thickness_m if t is None else t,
                   self.bore_radius_m if r is None else r)

    def refinements(self, *, divisions, fringe_m):
        n, margin = integer(divisions), real64(fringe_m)
        if n <= 0 or margin < 0 or self.ring_radius_m is None:
            raise ValueError("Mirror resolution requires actual rings, positive divisions and nonnegative margin")
        x, y = 0., 0.
        r = self.ring_radius_m+margin
        t = self.ring_thickness_m
        features = list(self.stages_m)
        features[-1] = min(features[-1], t)
        for _, stage, _, divisions, thickness, bore in self._sized_rings():
            i = stage-1
            features[i] = min(features[i], thickness, self.stages_m[i]/divisions-thickness,
                              self.ring_radius_m-bore)
        items = []
        for i, feature in enumerate(features, 1):
            box = Extent((x-r, y-r, self.edges_m[i-1]-margin), (x+r, y+r, self.edges_m[i]+t+margin))
            items.append(Refinement(("local", f"stage{i}"), box, Resolution.isotropic(feature/n)))
        return tuple(items)

    @property
    def endpoints(self):
        middle = tuple(f"midgrid_{i}" for i in range(1, len(self.stages_m)))
        return ("entry_grid", *middle, "backplate")

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in (*self.planes, self.backplate)}

    def wiring(self, instance):
        keys = tuple((instance, name) for name in self.endpoints)
        rows = {k: Connection(0., {k: 1.}) for k in keys}
        for name, stage, index, divisions in self._rings():
            fraction = index/divisions
            rows[instance, name] = Connection(0., {keys[stage-1]: 1.-fraction, keys[stage]: fraction})
        return Wiring(rows)

    @cached_property
    def electrodes(self) -> tuple[Electrode, ...]:
        if self.ring_radius_m is None:
            raise ValueError("An axial model without dimensions has no solid mirror geometry")
        plate = Cylinder(self.ring_radius_m, self.ring_thickness_m)
        solids = []
        for name, stage, index, divisions, thickness, bore in self._sized_rings():
            ring = bored(Cylinder(self.ring_radius_m, thickness), Cylinder(bore, thickness))
            z = self.edges_m[stage-1] + index * (self.stages_m[stage-1]/divisions)
            body = Body(name, ring, Placement(translation_m=(0., 0., z-thickness/2)))
            solids.append(Electrode(body, name))
        end = Body("backplate", plate, Placement(translation_m=(0., 0., self.edges_m[-1])))
        return (*solids, Electrode(end, end.name))

    def axial_inputs(self, drives, *, upstream_m=0., planes=(), stop_on=None):
        return dict(field=self.field(drives, upstream_m=upstream_m), planes=(*self.planes, *planes),
                    end_electrodes=(self.backplate,), stop_on=stop_on)
