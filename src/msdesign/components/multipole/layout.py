"""One local z axis. Site i is the ith positive rotation from the first pole."""

from dataclasses import dataclass
from math import cos, hypot, pi

from ...geometry.electrodes import Body
from ...geometry.placement import Placement
from ...physics.quantities import circle_direction, integer, real64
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
        # Minimum projection onto the normal of the bisecting plane.
        alpha = min(profile.half_angle_rad, (pi/2-pi/(2*order))/(profile.order-1))
        u, v = profile.front_m(alpha)
        return 2*(s*u-c*v)
    raise ValueError("A free contour needs an independent clearance check")


def rod_direction(order, site, angle_rad):
    n, i = integer(order), integer(site)
    if not 0 <= i < 2*n:
        raise ValueError("Site outside the array")
    # Construct exact opposites rather than evaluating trigonometry twice.
    return circle_direction(angle_rad+(i % n)*pi/n) * (1 if i < n else -1)


def rod_body(order, site, angle_rad, segment, aperture_m, profile):
    c, s = rod_direction(order, site, angle_rad)
    shape, offset = extruded(profile, aperture_m, segment.stop_m-segment.start_m)
    base = (offset*c, offset*s, segment.start_m)
    pose = (Placement(translation_m=base) if type(profile) is Round else
            Placement(((c, -s, 0), (s, c, 0), (0, 0, 1)), base))
    return Body(segment.label(f"rod_{site}"), shape, pose)
