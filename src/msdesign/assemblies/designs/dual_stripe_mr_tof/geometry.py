"""Parallel, opposed mirror installation and two symmetric stripe profiles."""
from dataclasses import dataclass, field, replace
from functools import cached_property

from ....components.ion_mirror.planar_gridless import PlanarGridlessMirror
from ....components.stripe_corrector import NormalizedProfile, StripeCorrector, StripeProfile
from ....geometry.placement import Placement, scale_factor
from ....geometry.stack import AffineLength
from ....physics.quantities import real64
from ...assembly import Assembly, Mount


_OPPOSITE = Placement(((-1, 0, 0), (0, 1, 0), (0, 0, -1)))


def _widths_m(outer, inner, y_m, entrance_z_m):
    a, b = outer.interval_m(y_m)
    c, d = inner.interval_m(y_m)
    if not 0 < c < d < a < b < entrance_z_m:
        raise ValueError("Expected separate stripe intervals inside the mirror entrances")
    return 2*(b-a), 2*(d-c)


@dataclass(frozen=True)
class DualStripeAnalyzer:
    mirror: PlanarGridlessMirror
    entrance_z_m: float
    center_y_m: float
    outer: StripeProfile | NormalizedProfile
    inner: StripeProfile | NormalizedProfile
    # The nominal turn belongs to the drift theory, not the installed metal.
    drift_length_m: float = field(metadata={"sweep": False})

    def __post_init__(self):
        if (type(self.mirror) is not PlanarGridlessMirror or
                any(type(p) not in (StripeProfile, NormalizedProfile) for p in (self.outer, self.inner))):
            raise TypeError("Expected a mirror design and two independent profiles")
        object.__setattr__(self, "center_y_m", real64(self.center_y_m))
        for key in ("entrance_z_m", "drift_length_m"):
            value = real64(getattr(self, key))
            if value <= 0:
                raise ValueError("Positive entrance coordinate and drift length required")
            object.__setattr__(self, key, value)
        self.widths_m(0.)
        self.widths_m(self.drift_length_m)
        inner, outer = (p.resolve() if isinstance(p, NormalizedProfile) else p for p in (self.inner, self.outer))
        inner.require_separation(outer, low_m=0., high_m=self.entrance_z_m)

    def widths_m(self, y_m):
        """One transit across four intervals at two biases. Check the actual evaluated section."""
        return _widths_m(self.outer, self.inner, y_m, self.entrance_z_m)

    def scaled(self, factor):
        f = scale_factor(factor)
        return DualStripeAnalyzer(self.mirror.scaled(f), f*self.entrance_z_m, f*self.center_y_m,
                                  self.outer.scaled(f), self.inner.scaled(f), f*self.drift_length_m)

    def mirror_mounts(self, negative: PlanarGridlessMirror | None = None):
        """The surveyed mirror solids are independent of the stripe end cuts."""
        def pose(mirror):
            front = mirror.frames["front"].translation_m[2]
            return Placement(translation_m=(0., self.center_y_m, self.entrance_z_m - front))

        negative = self.mirror if negative is None else negative
        return (Mount("positive", self.mirror, pose(self.mirror)),
                Mount("negative", negative, _OPPOSITE.compose(pose(negative))))

    def build_assembly(self, *, outer: StripeCorrector, inner: StripeCorrector, share_mirror_supplies: bool | None,
                 negative: PlanarGridlessMirror | None = None):
        """Require physical stripe designs in the positive-z frame, never infer metal from widths."""
        if (share_mirror_supplies is not None and type(share_mirror_supplies) is not bool
                or any(type(p) is not StripeCorrector for p in (outer, inner))):
            raise TypeError("Specify both fabricated stripes and the mirror supply arrangement")
        if (outer.profile != self.outer or inner.profile != self.inner
                or any(p.extend_start_m or p.extend_end_m for p in (outer, inner))):
            inner.physical_profile.require_separation(outer.physical_profile, low_m=0., high_m=self.entrance_z_m)
        mounts = list(self.mirror_mounts(negative))
        negative = mounts[1].part
        shared = []
        if share_mirror_supplies:
            if {k for _, k in negative.wiring("negative").inputs} != {k for _, k in self.mirror.wiring("positive").inputs}:
                raise ValueError("Shared mirror supplies require matching exposed terminals")
            shared.extend((("negative", k), ("positive", k))
                          for _, k in sorted(self.mirror.wiring("positive").inputs))
        for key, part in (("outer", outer), ("inner", inner)):
            mounts.extend((Mount(key, part), Mount(key+"_opposite", part, _OPPOSITE)))
            if share_mirror_supplies is not None:
                shared.append(((key+"_opposite", "bias"), (key, "bias")))
        return Assembly(tuple(mounts), shared=None if share_mirror_supplies is None else tuple(shared))

    def project_geometry(self, project):
        return replace(self, mirror=project(self.mirror))


@dataclass(frozen=True)
class StripeCut:
    """Flat end sections. Bridge widths are measured inward from the physical ends."""
    opening_m: float | AffineLength
    thickness_m: float | None = field(default=None, metadata={"label": "Overall stock thickness", "axis": "x"})
    start_bridge_m: float = 0.
    end_bridge_m: float = 0.
    extend_start_m: float = 0.
    extend_end_m: float = 0.
    plate_thickness_m: float | None = field(default=None, metadata={
        "hint": "Specify either one wall thickness or overall stock thickness including the opening."})

    def build(self, profile, common_m):
        gap = self.opening_m.at(common_m) if isinstance(self.opening_m, AffineLength) else real64(self.opening_m)
        if (self.thickness_m is None) == (self.plate_thickness_m is None):
            raise ValueError("Choose either overall stripe thickness or wall thickness")
        wall = (real64(self.thickness_m)-gap)/2 if self.plate_thickness_m is None else self.plate_thickness_m
        return StripeCorrector(profile, gap, wall,
                               self.start_bridge_m, self.end_bridge_m, self.extend_start_m, self.extend_end_m)


@dataclass(frozen=True)
class AnalyzerDesign:
    """Physical build. An omitted negative stack follows the positive design."""
    optics: DualStripeAnalyzer
    outer: StripeCut
    inner: StripeCut
    share_mirror_supplies: bool | None
    common_opening_m: float | None = None
    negative: PlanarGridlessMirror | None = None

    def __post_init__(self):
        linked = any(isinstance(c.opening_m, AffineLength) for c in (self.outer, self.inner))
        if linked != (self.common_opening_m is not None) or linked and real64(self.common_opening_m) <= 0:
            raise ValueError("A linked stripe requires one positive common opening")
        self.assembly

    @property
    def frames(self):
        """Nominal drift origin, with local +Z along the analyzer's +Y drift axis."""
        return {"drift": Placement(((1, 0, 0), (0, 0, 1), (0, -1, 0)))}

    @cached_property
    def assembly(self):
        return self.optics.build_assembly(
            outer=self.outer.build(self.optics.outer, self.common_opening_m),
            inner=self.inner.build(self.optics.inner, self.common_opening_m),
            share_mirror_supplies=self.share_mirror_supplies, negative=self.negative)

    def widths_m(self, y_m):
        """Open metal sections, including extensions outside the nominal drift interval."""
        return _widths_m(self.assembly.extract("outer"), self.assembly.extract("inner"),
                         y_m, self.optics.entrance_z_m)

    def edit_plate(self, side, key, **changes):
        """A single-side edit explicitly detaches that side. Keep the opposite design intact."""
        positive = self.optics.mirror
        negative = self.negative if self.negative is not None else positive
        if side == "positive":
            positive = positive.with_plate(key, **changes)
        elif side == "negative":
            negative = negative.with_plate(key, **changes)
        else:
            raise ValueError("Choose positive or negative")
        return replace(self, optics=replace(self.optics, mirror=positive), negative=negative)

    def project_geometry(self, project):
        return replace(self, optics=project(self.optics), share_mirror_supplies=None,
                       negative=None if self.negative is None else project(self.negative))
