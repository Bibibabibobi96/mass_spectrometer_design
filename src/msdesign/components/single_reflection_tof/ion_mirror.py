"""Independent one- or two-stage reflectron with a field-free flight interval."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ...fields.electric import AxialField
from ...fields.wiring import Connection, Wiring
from ...geometry.electrodes import Body, Electrode, IdealGrid
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder, bored
from ...geometry.extent import Extent
from ...fields.accuracy import Refinement, Resolution
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import integer, real64, vector


@dataclass(frozen=True, kw_only=True)
class Reflectron:
    """Fixed dimensions and passive divider geometry, independent of endpoint voltages."""

    drift_m: float
    stages_m: tuple[float, ...]
    entrance_z_m: float = 0.
    center_m: tuple[float, float] = (0., 0.)
    bore_radius_m: float | None = None
    ring_radius_m: float | None = None
    ring_thickness_m: float | None = None
    ring_counts: tuple[int, ...] | None = None
    shield_radius_m: float | None = None
    shield_wall_m: float | None = None
    shield_back_z_m: float | None = None
    shield_cap_m: float | None = None
    shield_gap_m: float | None = None
    detector_z_m: float | None = None
    detector_center_m: tuple[float, float] = (0., 0.)
    detector_radius_m: float | None = None
    detector_thickness_m: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "entrance_z_m", real64(self.entrance_z_m))
        object.__setattr__(self, "drift_m", real64(self.drift_m))
        for name in ("bore_radius_m", "ring_radius_m",
                     "ring_thickness_m", "shield_radius_m", "shield_wall_m", "shield_back_z_m",
                     "shield_cap_m", "shield_gap_m", "detector_z_m", "detector_radius_m",
                     "detector_thickness_m"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, real64(getattr(self, name)))
        stages = tuple(map(real64, self.stages_m))
        if not stages or min(self.drift_m, *stages) <= 0:
            raise ValueError("Specify positive drift and positive stage lengths")
        object.__setattr__(self, "stages_m", stages)
        object.__setattr__(self, "center_m", vector(self.center_m, 2))
        object.__setattr__(self, "detector_center_m", vector(self.detector_center_m, 2))
        if self.ring_counts is not None:
            counts = tuple(map(integer, self.ring_counts))
            if len(counts) != len(stages) or min(counts) < 0:
                raise ValueError("Nonnegative integer ring count required per stage")
            object.__setattr__(self, "ring_counts", counts)

        if self.bore_radius_m is not None and self.bore_radius_m <= 0:
            raise ValueError("Aperture must be positive")
        if self.detector_radius_m is not None and self.detector_radius_m <= 0:
            raise ValueError("Detector radius must be positive")
        if self.detector_thickness_m is not None and (
            self.detector_radius_m is None or self.detector_thickness_m <= 0
        ):
            raise ValueError("Solid detector requires positive radius and thickness")
        radius, thickness = self.ring_radius_m, self.ring_thickness_m
        if radius is not None or thickness is not None or self.ring_counts is not None:
            if (radius is None or thickness is None or self.bore_radius_m is None
                    or radius <= self.bore_radius_m or thickness <= 0):
                raise ValueError("Solid mirror requires positive thickness and outer radius beyond aperture")
            for length, count in zip(stages, self.ring_counts or ()):
                if count and thickness >= length/(count+1):
                    raise ValueError("Ring thickness must be below spacing")
        if any(a >= b for a, b in zip(self.edges_m, self.edges_m[1:])):
            raise ValueError("Mirror coordinates must increase strictly")
        shield = (self.shield_radius_m, self.shield_wall_m, self.shield_back_z_m,
                  self.shield_cap_m, self.shield_gap_m)
        if any(value is not None for value in shield):
            if (None in shield or min(self.shield_radius_m, self.shield_wall_m, self.shield_cap_m) <= 0
                    or self.shield_gap_m < 0 or self.shield_back_z_m + self.shield_cap_m >= self._shield_end):
                raise ValueError("Specify positive shield radius, wall, cap and span with nonnegative gap")

    @property
    def required_bores(self):
        return tuple(name for name, *_ in self._rings()) if self.ring_radius_m is not None else ()

    @cached_property
    def edges_m(self):
        edges = self.entrance_z_m + np.cumsum((0., self.drift_m, *self.stages_m))
        return tuple(map(real64, edges))

    @property
    def _shield_end(self):
        return self.edges_m[-1] + (self.ring_thickness_m or 0.) + self.shield_gap_m

    @property
    def _detector_z(self):
        return self.entrance_z_m if self.detector_z_m is None else self.detector_z_m

    def field(self, endpoint_voltages_v) -> AxialField:
        volts = vector(endpoint_voltages_v, len(self.stages_m)+1)
        return AxialField.from_potentials(self.edges_m, (volts[0], *volts))

    @cached_property
    def planes(self) -> tuple[ObservationPlane, ...]:
        grids = ("mirror_entrance", *self.endpoints[1:-1])
        mirror = tuple(ObservationPlane.axial(name, z, instance="tof", radius_m=self.bore_radius_m,
                                        center_xy_m=self.center_m)
                       for name, z in zip(grids, self.edges_m[1:-1], strict=True))
        detector = ObservationPlane.axial("detector", self._detector_z, instance="tof",
                                    radius_m=self.detector_radius_m, center_xy_m=self.detector_center_m)
        return (*mirror, detector)

    @property
    def backplate(self):
        """Axial model of the end electrode. Only a specified outer radius limits it."""
        return ObservationPlane.axial("reflectron_backplate", self.edges_m[-1], instance="tof",
                                      center_xy_m=self.center_m, radius_m=self.ring_radius_m)

    @property
    def ideal_grids(self):
        names = self.endpoints[:-1]
        return tuple(IdealGrid(p, group) for p, group in zip(self.planes[:-1], names, strict=True))

    def _rings(self):
        for stage, count in enumerate(self.ring_counts or (), 1):
            for index in range(1, count+1):
                yield f"reflectron_stage{stage}_ring_{index}", stage, index, count+1

    def refinements(self, *, divisions, fringe_m):
        n, margin = integer(divisions), real64(fringe_m)
        if n <= 0 or margin < 0 or self.ring_radius_m is None:
            raise ValueError("Mirror resolution requires actual rings, positive divisions and nonnegative margin")
        x, y = self.center_m
        r = self.ring_radius_m+margin
        t = self.ring_thickness_m
        items = []
        for i, length in enumerate(self.stages_m, 1):
            step = length/((self.ring_counts[i-1] if self.ring_counts else 0)+1)
            box = Extent((x-r, y-r, self.edges_m[i]-margin), (x+r, y+r, self.edges_m[i+1]+t+margin))
            items.append(Refinement(("local", f"stage{i}"), box, Resolution.isotropic(min(t, step-t)/n)))
        return tuple(items)

    @property
    def endpoints(self):
        middle = tuple(f"reflectron_midgrid_{i}" for i in range(1, len(self.stages_m)))
        return ("reflectron_entry_grid", *middle, "reflectron_backplate")

    @property
    def frames(self):
        return {"entrance": Placement(translation_m=(*self.center_m, self.entrance_z_m)),
                "mirror": Placement(translation_m=self.planes[0].center_m)}

    def wiring(self, instance):
        keys = tuple((instance, name) for name in self.endpoints)
        rows = {k: Connection(0., {k: 1.}) for k in keys}
        if self.shield_radius_m is not None or self.detector_thickness_m is not None:
            rows[instance, "common_ground"] = Connection(0., {})
        for name, stage, index, divisions in self._rings():
            fraction = index/divisions
            rows[instance, name] = Connection(0., {keys[stage-1]: 1.-fraction, keys[stage]: fraction})
        return Wiring(rows)

    @cached_property
    def electrodes(self) -> tuple[Electrode, ...]:
        solids = []

        def solid(name, low, high, radius, *, group=None, inner=None, center=self.center_m):
            shape = Cylinder(radius, high-low)
            if inner is not None:
                shape = bored(shape, Cylinder(inner, high-low))
            body = Body(name, shape, Placement(translation_m=(*center, low)))
            solids.append(Electrode(body, group or name))

        if self.ring_radius_m is not None:
            thickness = self.ring_thickness_m
            for name, stage, index, divisions in self._rings():
                z = self.edges_m[stage] + index * (self.stages_m[stage-1]/divisions)
                solid(name, z-thickness/2, z+thickness/2, self.ring_radius_m, inner=self.bore_radius_m)
            solid("reflectron_backplate", self.edges_m[-1], self.edges_m[-1]+thickness, self.ring_radius_m)
        if self.shield_radius_m is not None:
            far = self._shield_end
            near = self.shield_back_z_m + self.shield_cap_m
            outer = self.shield_radius_m + self.shield_wall_m
            solid("shield_rear_cap", self.shield_back_z_m, near, outer, group="common_ground")
            solid("shield_wall", near, far, outer, group="common_ground", inner=self.shield_radius_m)
            solid("shield_front_cap", far, far+self.shield_cap_m, outer, group="common_ground")
        if self.detector_thickness_m is not None:
            z = self._detector_z
            solid("detector", z-self.detector_thickness_m, z, self.detector_radius_m,
                  group="common_ground", center=self.detector_center_m)
        return tuple(solids)

    def trace(self, source, *, endpoint_voltages_v, tracer, stop_s):
        has_detector = self.detector_thickness_m is not None
        return tracer(source, self.field(endpoint_voltages_v), planes=self.planes, stop_s=stop_s,
                      end_electrodes=(self.backplate,),
                      stop_on=(("tof", "detector"), -1) if has_detector else None)
