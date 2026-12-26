"""Local gridded mirror. Z increases from the entrance grid toward the backplate."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from ....fields.electric import AxialVoltages
from ....fields.drive import StaticDrive
from ....fields.wiring import Connection, Wiring
from ....geometry.electrodes import Body, Electrode, IdealGrid
from ....geometry.measurement import Section
from ....geometry.placement import Placement
from ....geometry.solids import bored, half_widths
from ....geometry.extent import Extent
from ....fields.accuracy import Refinement, Resolution
from ....geometry.shapes import ObservationPlane
from ....geometry.stack import GRID_SIZES, ordered_values, plate, plane_size, ring_names, ring_sizes, size_axes, stack_feature_m
from ....physics.quantities import integer, real64, vector


def _section(radius, sides):
    if radius is not None and sides is not None:
        raise ValueError("Specify a radius or rectangular full sides, never both")
    return sides if radius is None else (2*radius,)


def _opening(value):
    return vector(value, 2) if isinstance(value, tuple) else real64(value)


def _named(rows):
    return ((key, ("name", "value")) for key, _ in rows or ())


@dataclass(frozen=True, kw_only=True)
class GriddedMirror:
    """Physical dimensions and divider taps, independent of operating voltages."""
    suggested_metrics = (
        ("reflection", ("potential_drop", "turning_margin", "flight_time")),
    )

    @property
    def measurement_sites(self):
        return {"backplate": Section.from_plane(self.backplate, self.frames["backplate"])}

    stages_m: tuple[float, ...]
    bore_radius_m: float | None = None
    ring_radius_m: float | None = None
    bore_sides_m: tuple[float, float] | None = field(default=None, metadata={"axis_names": size_axes})
    ring_sides_m: tuple[float, float] | None = field(default=None, metadata={"axis_names": size_axes})
    ring_thickness_m: float | None = None
    backplate_size_m: tuple[float, ...] | None = field(default=None, metadata={
        "axis_names": size_axes, "hint": "One diameter or full X and Y dimensions."})
    backplate_thickness_m: float | None = None
    ring_counts: tuple[int, ...] | None = None
    ring_keys: tuple[str, ...] = field(default=(), metadata={
        "advanced": True, "hint": "One unique name per ring in physical order. Keep names when editing the stack."})
    ring_sizes_m: tuple[tuple[str, float | None, float | tuple[float, float] | None], ...] = field(default=(), metadata={
        "advanced": True, "axis_names": lambda rows: (
            (key, ("name", "thickness", ("bore", ("x", "y")) if isinstance(a, tuple) else "bore_radius"))
            for key, _, a in rows),
        "hint": "Per ring [name, thickness, bore radius or [X, Y]]. Use null to inherit."})
    grid_sizes_m: tuple[tuple[str, tuple[float, ...]], ...] = field(default=(), metadata=GRID_SIZES)
    ring_positions_m: tuple[tuple[str, float], ...] = field(default=(), metadata={
        "advanced": True, "axis_names": _named, "hint": "Per ring [name, center from stage entrance]. Omit for even pitch."})
    dividers: tuple[tuple[str, float | None], ...] | None = field(default=(), metadata={
        "advanced": True, "axis_names": _named,
        "hint": "Per ring [name, fixed voltage fraction or null for own terminal]. Omit for position weighting."})

    def __post_init__(self):
        stages = tuple(map(real64, self.stages_m))
        if not stages or min(stages) <= 0:
            raise ValueError("Specify positive stage lengths")
        object.__setattr__(self, "stages_m", stages)
        if any(a >= b for a, b in zip(self.edges_m, self.edges_m[1:])):
            raise ValueError("Mirror coordinates must increase strictly")
        for name in ("bore_radius_m", "ring_radius_m", "ring_thickness_m", "backplate_thickness_m"):
            if (v := getattr(self, name)) is not None:
                if real64(v) <= 0:
                    raise ValueError("Specify positive radii and thicknesses")
                object.__setattr__(self, name, real64(v))
        for name in ("bore_sides_m", "ring_sides_m"):
            if (v := getattr(self, name)) is not None:
                sides = vector(v, 2)
                if min(sides) <= 0:
                    raise ValueError("Specify positive rectangular sides")
                object.__setattr__(self, name, sides)
        if self.ring_counts is not None:
            counts = tuple(map(integer, self.ring_counts))
            if len(counts) != len(stages) or min(counts) < 0:
                raise ValueError("Nonnegative integer ring count required per stage")
            object.__setattr__(self, "ring_counts", counts)
        defaults = (f"stage{i}_ring_{j+1}" for i, n in enumerate(self.ring_counts or (), 1) for j in range(n))
        names = ring_names(self.ring_keys, defaults, (*self.endpoints, "entrance"))
        object.__setattr__(self, "ring_keys", names)
        object.__setattr__(self, "ring_sizes_m", ring_sizes(self.ring_sizes_m, names, opening=_opening))
        object.__setattr__(self, "ring_positions_m", ordered_values(self.ring_positions_m, names, real64))
        grids = ordered_values(self.grid_sizes_m, self.endpoints[:-1], lambda v: tuple(map(real64, v)))
        object.__setattr__(self, "grid_sizes_m", grids)
        if self.dividers is not None:
            taps = ordered_values(self.dividers, names, lambda f: None if f is None else real64(f))
            if any(f is not None and not 0 <= f <= 1 for _, f in taps):
                raise ValueError("Fixed divider fraction must be between zero and one")
            object.__setattr__(self, "dividers", taps)
        outer = _section(self.ring_radius_m, self.ring_sides_m)
        opening = _section(self.bore_radius_m, self.bore_sides_m)
        if self.backplate_size_m is not None:
            object.__setattr__(self, "backplate_size_m", tuple(map(real64, self.backplate_size_m)))
        else:
            object.__setattr__(self, "backplate_size_m", outer)
        if self.backplate_thickness_m is None:
            object.__setattr__(self, "backplate_thickness_m", self.ring_thickness_m)
        if names and (outer is None or self.backplate_thickness_m is None):
            raise ValueError("A ring stack needs outer dimensions and a backplate")
        if self.backplate_size_m is not None or self.backplate_thickness_m is not None:
            if self.backplate_size_m is None or self.backplate_thickness_m is None:
                raise ValueError("The backplate requires thickness and outer dimensions")
            if opening is None and len(grids) != len(stages):
                raise ValueError("A solid mirror requires finite dimensions on every grid")
            self.electrodes
        self.planes

    def inactive_inputs(self):
        inactive = set()
        if not self.ring_keys:
            inactive.update(("ring_sides_m", "ring_radius_m", "ring_thickness_m"))
        if len(self.ring_sizes_m) == len(self.ring_keys):
            if all(t is not None for _, t, _ in self.ring_sizes_m):
                inactive.add("ring_thickness_m")
            if len(self.grid_sizes_m) == len(self.stages_m) and all(a is not None for _, _, a in self.ring_sizes_m):
                inactive.update(("bore_sides_m", "bore_radius_m"))
        return inactive

    @property
    def required_bores(self):
        return self.ring_keys

    @cached_property
    def edges_m(self):
        return tuple(map(real64, np.cumsum((0., *self.stages_m))))

    @property
    def endpoints(self):
        middle = tuple(f"midgrid_{i}" for i in range(1, len(self.stages_m)))
        return ("entry_grid", *middle, "backplate")

    def static_drives(self, potentials_v):
        if self.dividers is None:
            raise ValueError("Missing mirror divider assignments")
        terminals = (*self.endpoints, *(key for key, f in self.dividers if f is None))
        return {key: StaticDrive(v) for key, v in zip(terminals, potentials_v, strict=True)}

    def require_linear_profile(self):
        if self.dividers != ():
            raise ValueError("The ideal linear model requires position-weighted rings")

    def axial_drives(self, drives):
        self.require_linear_profile()
        if drives.keys() != set(self.endpoints):
            raise ValueError("Specify exactly the endpoint drives")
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
        sizes = dict(self.grid_sizes_m)
        default = _section(self.bore_radius_m, self.bore_sides_m)
        return tuple(ObservationPlane.axial("entrance" if i == 0 else k, self.edges_m[i], "mirror",
                                            **plane_size(sizes.get(k, default)))
                     for i, k in enumerate(self.endpoints[:-1]))

    @property
    def backplate(self):
        return ObservationPlane.axial("backplate", self.edges_m[-1], "mirror", **plane_size(self.backplate_size_m))

    @property
    def ideal_grids(self):
        return tuple(IdealGrid(p, group) for p, group in zip(self.planes, self.endpoints[:-1], strict=True))

    @cached_property
    def _rings(self):
        """Use one resolved center for the solid and its position-weighted potential."""
        sizes = {name: (t, a) for name, t, a in self.ring_sizes_m}
        centers = dict(self.ring_positions_m)
        default = _section(self.bore_radius_m, self.bore_sides_m)
        outer = _section(self.ring_radius_m, self.ring_sides_m)
        keys = iter(self.ring_keys)
        items = []
        for i, count in enumerate(self.ring_counts or ()):
            previous = self.edges_m[i]
            for index in range(1, count+1):
                key = next(keys)
                t, opening = sizes.get(key, (None, None))
                thickness = self.ring_thickness_m if t is None else t
                if thickness is None or opening is None and default is None:
                    raise ValueError(f"Specify thickness and aperture for ring {key}")
                aperture = default if opening is None else opening if isinstance(opening, tuple) else (2*opening,)
                ring = bored(plate(outer, thickness), plate(aperture, thickness))
                fraction = centers[key]/self.stages_m[i] if key in centers else index/(count+1)
                z = self.edges_m[i] + centers.get(key, fraction*self.stages_m[i])
                start, stop = z-thickness/2, z+thickness/2
                if not previous < start < stop < self.edges_m[i+1]:
                    raise ValueError("Rings must clear neighbors and stage boundaries in the specified order")
                previous = stop
                body = Body(key, ring, Placement(translation_m=(0., 0., start)))
                items.append((i, fraction, Electrode(body, key)))
        return tuple(items)

    def refinements(self, *, divisions, fringe_m):
        n, margin = integer(divisions), real64(fringe_m)
        if n <= 0 or margin < 0 or self.backplate_size_m is None:
            raise ValueError("Mirror resolution requires physical dimensions and positive divisions")
        result = []
        for i, (a, b) in enumerate(zip(self.edges_m, self.edges_m[1:])):
            rings = [el.body for stage, _, el in self._rings if stage == i]
            feature = stack_feature_m(a, b, rings)
            solids = [r.shape.base for r in rings]
            if i == len(self.stages_m)-1:
                solids.append(self.electrodes[-1].body.shape)
                feature = min(feature, self.backplate_thickness_m)
                b += self.backplate_thickness_m
            spans = [half_widths(shape) for shape in solids]
            for grid in self.planes[i:i+2]:
                spans.append(grid.half_widths_m or (grid.radius_m,)*2)
            x, y = np.max(spans, axis=0)+margin
            box = Extent((-x, -y, a-margin), (x, y, b+margin))
            result.append(Refinement(("local", f"stage{i+1}"), box, Resolution.isotropic(feature/n)))
        return tuple(result)

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in (*self.planes, self.backplate)}

    def project_geometry(self, project):
        return replace(self, dividers=None)

    def wiring(self, instance):
        if self.dividers is None:
            raise ValueError("Missing mirror divider assignments")
        keys = tuple((instance, name) for name in self.endpoints)
        rows = {k: Connection(0., {k: 1.}) for k in keys}
        ratios = dict(self.dividers)
        for i, fraction, ring in self._rings:
            key = instance, ring.group
            f = ratios.get(ring.group, fraction)
            gains = {key: 1.} if f is None else {k: gain for k, gain in ((keys[i], 1.-f), (keys[i+1], f)) if gain}
            rows[key] = Connection(0., gains)
        return Wiring(rows)

    @cached_property
    def electrodes(self) -> tuple[Electrode, ...]:
        if self.backplate_size_m is None:
            raise ValueError("An axial model without dimensions has no solid mirror geometry")
        shape = plate(self.backplate_size_m, self.backplate_thickness_m)
        end = Body("backplate", shape, Placement(translation_m=(0., 0., self.edges_m[-1])))
        return (*(ring for _, _, ring in self._rings), Electrode(end, end.name))

    def axial_inputs(self, drives, *, upstream_m=0., planes=(), stop_on=None):
        return dict(field=self.field(drives, upstream_m=upstream_m), planes=(*self.planes, *planes),
                    end_electrodes=(self.backplate,), stop_on=stop_on)
