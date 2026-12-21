"""Parallel electrode stack. Local z increases into the mirror from the first face."""
from dataclasses import dataclass
from functools import cached_property

from ....fields.wiring import Connection, Wiring
from ....geometry.electrodes import Body, Electrode
from ....geometry.placement import Placement, scale_factor
from ....geometry.shapes import ObservationPlane
from ....geometry.solids import Box, bored
from ....physics.quantities import real64, vector


@dataclass(frozen=True)
class Plate:
    width_m: float
    length_m: float
    thickness_m: float
    group: str
    slot_m: tuple[float, float] | None = None

    def __post_init__(self):
        for name in ("width_m", "length_m", "thickness_m"):
            size = real64(getattr(self, name))
            if size <= 0:
                raise ValueError("Positive plate dimensions required")
            object.__setattr__(self, name, size)
        if type(self.group) is not str or not self.group.strip():
            raise ValueError("A plate must belong to a named potential group")
        if self.slot_m is not None:
            x, y = vector(self.slot_m, 2)
            if not (0 < x < self.width_m and 0 < y < self.length_m):
                raise ValueError("Slot requires positive clearance on all four sides")
            object.__setattr__(self, "slot_m", (x, y))

    def scaled(self, factor):
        slot = None if self.slot_m is None else tuple(factor*s for s in self.slot_m)
        return Plate(self.width_m*factor, self.length_m*factor, self.thickness_m*factor, self.group, slot)


@dataclass(frozen=True)
class PlanarGridlessMirror:
    plates: tuple[Plate, ...]
    gaps_m: tuple[float, ...]
    grounded: tuple[str, ...] = ()

    def __post_init__(self):
        plates, gaps = tuple(self.plates), tuple(map(real64, self.gaps_m))
        if (not plates or len(plates) != len(gaps)+1 or any(type(p) is not Plate for p in plates)
                or any(p.slot_m is None for p in plates[:-1]) or plates[0].slot_m is None):
            raise ValueError("Give each gap and every aperture. Only the last plate can be solid")
        for a, gap, b in zip(plates[:-1], gaps, plates[1:], strict=True):
            if gap < 0 or gap == 0 and a.group != b.group:
                raise ValueError("Touching plates must share a potential group")
        grounded = tuple(self.grounded)
        if not set(grounded) <= {p.group for p in plates} or len(set(grounded)) != len(grounded):
            raise ValueError("Unknown or duplicate grounded group")
        object.__setattr__(self, "plates", plates)
        object.__setattr__(self, "gaps_m", gaps)
        object.__setattr__(self, "grounded", grounded)

    def scaled(self, factor):
        f = scale_factor(factor)
        return PlanarGridlessMirror(tuple(p.scaled(f) for p in self.plates),
                                    tuple(f*g for g in self.gaps_m), self.grounded)

    @property
    def frames(self):
        return {"entrance": Placement()}

    @property
    def planes(self):
        widths = tuple(s/2 for s in self.plates[0].slot_m)
        return (ObservationPlane.axial("entrance", 0., half_widths_m=widths),)

    @cached_property
    def electrodes(self):
        result, z = [], 0.
        for i, (p, gap) in enumerate(zip(self.plates, (*self.gaps_m, 0.), strict=True), 1):
            shape = Box(p.width_m, p.length_m, p.thickness_m)
            if p.slot_m is not None:
                shape = bored(shape, Box(*p.slot_m, p.thickness_m))
            body = Body(f"plate_{i}", shape, Placement(translation_m=(0., 0., z)))
            result.append(Electrode(body, p.group))
            z += p.thickness_m + gap
        return tuple(result)

    def wiring(self, instance):
        return Wiring({(instance, p.group): Connection(0., {} if p.group in self.grounded
                                                       else {(instance, p.group): 1.})
                       for p in self.plates})
