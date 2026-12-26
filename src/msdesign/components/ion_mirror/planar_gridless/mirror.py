"""Parallel electrode stack. Local z increases into the mirror from the first face."""
from dataclasses import dataclass, field, replace
from functools import cached_property

from ....fields.wiring import Connection, Wiring
from ....geometry.electrodes import Body, Electrode
from ....geometry.measurement import Section
from ....geometry.placement import Placement, scale_factor
from ....geometry.shapes import ObservationPlane
from ....geometry.solids import Boolean, Box, Moved
from ....geometry.stack import AffineLength, StackFace, stack_positions
from ....physics.quantities import real64, vector


@dataclass(frozen=True)
class Plate:
    geometric_inputs_only = True
    width_m: float
    length_m: float
    thickness_m: float
    slot_m: tuple[float | AffineLength, float] | None = field(
        default=None, metadata={"axes": ("Width X", "Length Y"), "optional": "Solid cover"})
    offset_m: tuple[float, float] = field(default=(0., 0.), metadata={"axis_names": lambda value: ("x", "y")})

    def __post_init__(self):
        for key in ("width_m", "length_m", "thickness_m"):
            size = real64(getattr(self, key))
            if size <= 0:
                raise ValueError("Positive plate dimensions required")
            object.__setattr__(self, key, size)
        object.__setattr__(self, "offset_m", tuple(vector(self.offset_m, 2)))
        if self.slot_m is None:
            if any(self.offset_m):
                raise ValueError("Solid cover has no aperture offset")
        else:
            width, length = self.slot_m
            if real64(length) <= 0 or length+2*abs(self.offset_m[1]) >= self.length_m:
                raise ValueError("Slot requires positive clearance on all four sides")
            object.__setattr__(self, "slot_m", (width if isinstance(width, AffineLength) else real64(width), real64(length)))
            if not isinstance(width, AffineLength):
                self.opening()

    def inactive_inputs(self):
        return {"offset_m"} if self.slot_m is None else set()

    def opening(self, common_m=None):
        if self.slot_m is None:
            return None
        width, length = self.slot_m
        x = width.at(common_m) if isinstance(width, AffineLength) else real64(width)
        if x <= 0 or x+2*abs(self.offset_m[0]) >= self.width_m:
            raise ValueError("Slot requires positive clearance on all four sides")
        return x, length

    def scaled(self, factor):
        f = scale_factor(factor)
        slot = None
        if self.slot_m is not None:
            width, length = self.slot_m
            scaled = replace(width, offset_m=f*width.offset_m) if isinstance(width, AffineLength) else f*width
            slot = (scaled, f*length)
        return Plate(self.width_m*f, self.length_m*f, self.thickness_m*f, slot, tuple(f*x for x in self.offset_m))

    def solid(self, common_m=None):
        shape = Box(self.width_m, self.length_m, self.thickness_m)
        slot = self.opening(common_m)
        if slot is None:
            return shape
        cut = Box(*slot, self.thickness_m)
        if any(self.offset_m):
            cut = Moved(cut, Placement(translation_m=(*self.offset_m, 0.)))
        return Boolean("difference", shape, (cut,))


@dataclass(frozen=True)
class PlanarGridlessMirror:
    suggested_metrics = (
        ("reflection", ("axial_profile", "mirror_symmetry", "transverse_focusing")),
    )

    @property
    def measurement_sites(self):
        return {("plate", name): Section(Placement(translation_m=(*p.offset_m, z+p.thickness_m/2)))
                for (name, p), z in zip(self.plates, self.positions[0], strict=True)}

    plates: tuple[tuple[str, Plate], ...] = field(metadata={
        "axis_names": lambda rows: ((key, ("name", "size")) for key, _ in rows)})
    gaps_m: tuple[float | None, ...]
    groups: tuple[tuple[str, str], ...] | None = None
    grounded: tuple[str, ...] = ()
    anchor: str | None = None
    face: StackFace = "front"
    length_m: float | None = None
    common_width_m: float | None = None

    def __post_init__(self):
        plates = tuple((name, p) for name, p in self.plates)
        names = [name for name, _ in plates]
        if (not plates or len(set(names)) != len(plates) or
                any(type(n) is not str or not n.strip() or "/" in n or type(p) is not Plate for n, p in plates)
                or plates[0][1].slot_m is None or any(p.slot_m is None for _, p in plates[:-1])):
            raise ValueError("Supply unique plate keys and apertures except for an optional solid cover")
        object.__setattr__(self, "plates", plates)
        object.__setattr__(self, "gaps_m", tuple(None if g is None else real64(g) for g in self.gaps_m))
        object.__setattr__(self, "grounded", tuple(self.grounded))
        if self.anchor is None:
            object.__setattr__(self, "anchor", names[0])
        linked = any(p.slot_m and isinstance(p.slot_m[0], AffineLength) for _, p in plates)
        if linked != (self.common_width_m is not None) or linked and real64(self.common_width_m) <= 0:
            raise ValueError("A linked aperture needs one positive common width")
        for _, p in plates:
            p.opening(self.common_width_m)
        _, gaps = self.positions
        if self.groups is None:
            if self.grounded:
                raise ValueError("Missing groups for ground assignment")
            return
        groups = dict(self.groups)
        if (set(groups) != set(names) or len(groups) != len(self.groups)
                or any(type(g) is not str or not g.strip() for g in groups.values())
                or not set(self.grounded) <= set(groups.values()) or len(set(self.grounded)) != len(self.grounded)):
            raise ValueError("Each plate needs one named group and known grounds")
        object.__setattr__(self, "groups", tuple((n, groups[n]) for n in names))
        for a, b, gap in zip(names[:-1], names[1:], gaps, strict=True):
            if gap == 0 and groups[a] != groups[b]:
                raise ValueError("Touching plates must share a potential group")

    @cached_property
    def positions(self):
        names = [n for n, _ in self.plates]
        return stack_positions((p.thickness_m for _, p in self.plates), self.gaps_m,
                               anchor=names.index(self.anchor), face=self.face, length_m=self.length_m)

    def with_plate(self, name, **changes):
        if name not in dict(self.plates):
            raise KeyError(name)
        return replace(self, plates=tuple((n, replace(p, **changes) if n == name else p) for n, p in self.plates))

    def scaled(self, factor):
        f = scale_factor(factor)
        return replace(self, plates=tuple((n, p.scaled(f)) for n, p in self.plates),
                       gaps_m=tuple(f*g if g is not None else None for g in self.gaps_m),
                       length_m=None if self.length_m is None else self.length_m*f,
                       common_width_m=None if self.common_width_m is None else self.common_width_m*f)

    @property
    def frames(self):
        starts = self.positions[0]
        front, back = starts[0], starts[-1]+self.plates[-1][1].thickness_m
        return {"entrance": self.planes[0].placement,
                "front": Placement(translation_m=(0., 0., front)),
                "rear": Placement(translation_m=(0., 0., back)),
                "center": Placement(translation_m=(0., 0., (front+back)/2))}

    @property
    def planes(self):
        plate = self.plates[0][1]
        widths = tuple(s/2 for s in plate.opening(self.common_width_m))
        return (ObservationPlane.axial("entrance", self.positions[0][0], half_widths_m=widths,
                                       center_xy_m=plate.offset_m),)

    @cached_property
    def bodies(self):
        return tuple(Body(n, p.solid(self.common_width_m), Placement(translation_m=(0., 0., z)))
                     for (n, p), z in zip(self.plates, self.positions[0], strict=True))

    def _groups(self):
        if self.groups is None:
            raise ValueError("Missing mirror electrical assignments")
        return dict(self.groups)

    @property
    def electrodes(self):
        groups = self._groups()
        return tuple(Electrode(b, groups[b.name]) for b in self.bodies)

    def wiring(self, instance):
        return Wiring({(instance, g): Connection(0., {} if g in self.grounded else {(instance, g): 1.})
                       for g in self._groups().values()})

    def project_geometry(self, project):
        return replace(self, groups=None, grounded=())
