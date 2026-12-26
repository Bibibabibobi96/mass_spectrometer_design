"""Finite electrodes and separate, ideal nonrelativistic sector optics."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import log1p, sqrt
from typing import Literal, get_args

from ...fields.accuracy import Refinement, Resolution
from ...fields.query import RestrictedField
from ...fields.radial import RadialField
from ...fields.wiring import Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.extent import Extent
from ...geometry.placement import Placement
from ...geometry.sector import SectorWindow
from ...physics.quantities import circle_direction, integer, real64


SectorShape = Literal["cylinder", "sphere"]


@dataclass(frozen=True)
class CenteredWindow:
    """Keep the mechanical center radius fixed while varying the full radial clearance."""
    radius_m: float
    gap_m: float
    height_m: float
    sweep_rad: float

    def __post_init__(self):
        for k in ("radius_m", "gap_m", "height_m", "sweep_rad"):
            object.__setattr__(self, k, real64(getattr(self, k)))

    @property
    def opening(self):
        return SectorWindow(self.radius_m-self.gap_m/2, self.radius_m+self.gap_m/2, self.height_m, self.sweep_rad)


@dataclass(frozen=True)
class SectorChange:
    """Endpoint angular offsets increase along the nominal flight direction."""
    name: str
    thickness_m: float | None = None
    height_m: float | None = None
    entrance_rad: float = 0.
    exit_rad: float = 0.

    def __post_init__(self):
        if self.name not in ("inner", "outer"):
            raise ValueError("Choose the inner or outer electrode")
        for k in ("thickness_m", "height_m", "entrance_rad", "exit_rad"):
            if getattr(self, k) is not None:
                value = real64(getattr(self, k))
                if k.endswith("_m") and value <= 0:
                    raise ValueError("Positive electrode dimensions required")
                object.__setattr__(self, k, value)


@dataclass(frozen=True)
class ElectricSector:
    geometric_inputs_only = True
    suggested_metrics = (
        ("bending", ("radial_field", "orbit_error", "dispersion")),
    )

    def path_section(self, fraction):
        return self.opening.path_section(fraction)

    window: SectorWindow | CenteredWindow
    thickness_m: float
    shape: SectorShape
    editable_electrodes = ("inner", "outer")
    changes: tuple[SectorChange, ...] = field(default=(), metadata={
        "electrode_changes": True, "axis_names": lambda rows: (r.name for r in rows)})

    def inactive_inputs(self):
        return {"thickness_m"} if sum(c.thickness_m is not None for c in self.changes) == 2 else set()

    @property
    def opening(self):
        return self.window.opening if isinstance(self.window, CenteredWindow) else self.window

    def __post_init__(self):
        object.__setattr__(self, "changes", tuple(self.changes))
        object.__setattr__(self, "thickness_m", real64(self.thickness_m))
        if self.thickness_m <= 0 or self.shape not in get_args(SectorShape):
            raise ValueError("Specify a positive wall thickness and cylinder or sphere")
        if len({c.name for c in self.changes}) != len(self.changes):
            raise ValueError("Use one change per sector electrode")
        bands = self._bands
        if self.shape == "sphere" and (self.opening.height_m >= 2*self.opening.inner_m or
                                      any(b.height_m >= 2*b.inner_m for b, _ in bands)):
            raise ValueError("Spherical electrodes must stay clear of both poles")

    @cached_property
    def _bands(self):
        w = self.opening
        sign = 1 if w.sweep_rad > 0 else -1
        edits = {c.name: c for c in self.changes}
        result = []
        for name in self.editable_electrodes:
            c = edits.get(name) or SectorChange(name)
            t = c.thickness_m or self.thickness_m
            a, b = (w.inner_m-t, w.inner_m) if name == "inner" else (w.outer_m, w.outer_m+t)
            sweep = abs(w.sweep_rad)+c.exit_rad-c.entrance_rad
            if sweep <= 0:
                raise ValueError("Sector ends must stay ordered")
            result.append((SectorWindow(a, b, c.height_m or w.height_m, sign*sweep), sign*c.entrance_rad))
        return tuple(result)

    @property
    def electrodes(self):
        result = []
        for key, (band, start) in zip(self.editable_electrodes, self._bands):
            c, s = circle_direction(start)
            pose = Placement(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
            result.append(Electrode(Body(key, band.solid(spherical=self.shape == "sphere"), pose), key))
        return tuple(result)

    def wiring(self, instance):
        return Wiring.direct(instance, ("inner", "outer"))

    @property
    def frames(self):
        return self.opening.frames

    @property
    def planes(self):
        w = self.opening
        # A spherical inner wall curves toward the axis away from the equator.
        if self.shape == "sphere":
            w = replace(w, inner_m=sqrt(w.inner_m**2-(w.height_m/2)**2))
        return w.planes

    def refinements(self, *, divisions, fringe_m):
        n, f = integer(divisions), real64(fringe_m)
        if n < 1 or f < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        w = self.opening
        a = self._bands[1][0].outer_m+f
        h = max(b.height_m for b, _ in self._bands)/2+f
        scale = min(w.outer_m-w.inner_m, *(min(b.outer_m-b.inner_m, b.height_m, b.inner_m*abs(b.sweep_rad))
                                           for b, _ in self._bands))/n
        return (Refinement(("local", "gap"), Extent((-a, -a, -h), (a, a, h)), Resolution.isotropic(scale)),)

    def voltages_v(self, species, *, radius_m, kinetic_j, orbit_v):
        """Both potentials for a tangential circular orbit, including the common reference."""
        self._check_ends()
        r, energy, phi = map(real64, (radius_m, kinetic_j, orbit_v))
        self.opening.orbit(r)
        if energy <= 0 or not species.charge_c:
            raise ValueError("Specify a positive orbit energy and signed charge")

        def potential(distance):
            drop = (distance-r)/distance if self.shape == "sphere" else log1p((distance-r)/r)
            return phi+2*energy/species.charge_c*drop
        return {"inner": potential(self.opening.inner_m), "outer": potential(self.opening.outer_m)}

    def _check_ends(self):
        w = self.opening
        if any(start or b.height_m != w.height_m or b.sweep_rad != w.sweep_rad for b, start in self._bands):
            raise ValueError("Use the installed field for unequal sector ends")

    def ideal_field(self, *, inner_v, outer_v, instance, placement=Placement()):
        w = self.opening
        self._check_ends()
        axis = None if self.shape == "sphere" else placement.rotation[:, 2]
        field = RadialField(w.inner_m, w.outer_m, inner_v, outer_v, placement.translation_m, axis, instance)
        return RestrictedField(field, w.cuts(placement, instance))

    def optics(self, *, radius_m):
        from ...analysis.optics.rays import sector_optics
        self._check_ends()
        self.opening.orbit(radius_m)
        n = 1 if self.shape == "sphere" else 2
        return sector_optics(radius_m=radius_m, angle_rad=abs(self.opening.sweep_rad),
                             radial_index=n, vertical_index=2-n, variable="total_energy_over_kinetic")
