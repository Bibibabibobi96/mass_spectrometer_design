"""One local z axis. Site i is the ith positive rotation from the first pole."""

from dataclasses import dataclass, field
from math import cos, hypot, pi

from ...geometry.electrodes import Body
from ...geometry.placement import Placement
from ...geometry.stack import StackFace, stack_positions
from ...physics.quantities import integer, paired_direction, real64
from .design import _sine, gap_m
from .profiles import Ellipse, Equipotential, Round, extruded


@dataclass(frozen=True)
class Segment:
    """Named axial interval. Omit sites for all poles, or select zero-based sites."""

    name: str
    start_m: float
    stop_m: float
    sites: tuple[int, ...] = ()

    def __post_init__(self):
        a, b = real64(self.start_m), real64(self.stop_m)
        sites = tuple(map(integer, self.sites))
        if (type(self.name) is not str or (self.name and not self.name.isidentifier())
                or a >= b or len(set(sites)) != len(sites)):
            raise ValueError("Require a segment key, positive length and unique sites")
        object.__setattr__(self, "start_m", a)
        object.__setattr__(self, "stop_m", b)
        object.__setattr__(self, "sites", sites)

    def polarity(self, i):
        return (self.label("odd"), -1) if i%2 else (self.label("even"), 1)

    def pairs(self, order):
        return dict(self.polarity(i) for i in self.sites or range(2*order)).items()

    def label(self, local):
        return f"{self.name}_{local}" if self.name else local


@dataclass(frozen=True)
class SegmentStack:
    """Full straight banks dimensioned by lengths and gaps relative to one named face."""
    lengths_m: tuple[tuple[str, float], ...] = field(metadata={
        "axis_names": lambda rows: ((name, ("name", "length_m")) for name, _ in rows)})
    gaps_m: tuple[float | None, ...] = field(metadata={
        "axis_keys": lambda stack: (f"{a[0]}/{b[0]}" for a, b in zip(stack.lengths_m, stack.lengths_m[1:]))})
    anchor: str
    face: StackFace = "front"
    length_m: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "lengths_m", tuple((k, real64(v)) for k, v in self.lengths_m))
        object.__setattr__(self, "gaps_m", tuple(None if x is None else real64(x) for x in self.gaps_m))
        if self.length_m is not None:
            object.__setattr__(self, "length_m", real64(self.length_m))

    def banks(self):
        names, lengths = zip(*self.lengths_m)
        starts, _ = stack_positions(lengths, self.gaps_m, anchor=names.index(self.anchor),
                                    face=self.face, length_m=self.length_m)
        return tuple(Segment(name, z, z+length) for (name, length), z in zip(self.lengths_m, starts))


def transverse_gap_m(order, aperture_m, profile):
    """Minimum separation of mirror-related neighbors in a full regular array."""
    s = _sine(order)
    if type(profile) is Round:
        return gap_m(order, aperture_m, profile.radius_m)
    c = cos(pi/(2*order))
    if type(profile) is Ellipse:
        a, b = profile.radial_m, profile.tangential_m
        return 2*((aperture_m+a)*s-hypot(a*s, b*c))
    if type(profile) is Equipotential:
        # For a matching order the bisector distance decreases up to the cut.
        u, v = profile.endpoint_m(order, aperture_m)
        return 2*(s*u-c*v)
    raise ValueError("A free contour needs an independent clearance check")


def rod_body(order, site, angle_rad, segment, aperture_m, profile):
    """Install one resolved section (round, elliptic or a closed contour)."""
    c, s = paired_direction(order, site, angle_rad)
    shape, offset = extruded(profile, aperture_m, segment.stop_m-segment.start_m)
    base = (offset*c, offset*s, segment.start_m)
    pose = (Placement(translation_m=base) if type(profile) is Round else
            Placement(((c, -s, 0), (s, c, 0), (0, 0, 1)), base))
    return Body(segment.label(f"rod_{site}"), shape, pose)
