"""Parallel, opposed mirror installation and two symmetric stripe profiles."""
from dataclasses import dataclass

from ....components.ion_mirror.planar_gridless import PlanarGridlessMirror
from ....components.stripe_corrector import StripeCorrector, StripeProfile
from ....geometry.placement import Placement, scale_factor
from ....physics.quantities import real64
from ...assembly import Assembly, Mount


_OPPOSITE = Placement(((-1, 0, 0), (0, 1, 0), (0, 0, -1)))


@dataclass(frozen=True)
class DualStripeAnalyzer:
    mirror: PlanarGridlessMirror
    entrance_z_m: float
    center_y_m: float
    outer: StripeProfile
    inner: StripeProfile
    drift_length_m: float

    def __post_init__(self):
        if (type(self.mirror) is not PlanarGridlessMirror or
                any(type(p) is not StripeProfile for p in (self.outer, self.inner))):
            raise TypeError("Expected a mirror design and two independent profiles")
        object.__setattr__(self, "center_y_m", real64(self.center_y_m))
        for key in ("entrance_z_m", "drift_length_m"):
            value = real64(getattr(self, key))
            if value <= 0:
                raise ValueError("Positive entrance coordinate and drift length required")
            object.__setattr__(self, key, value)
        self.widths_m(0.)
        self.widths_m(self.drift_length_m)

    def widths_m(self, y_m):
        """One transit across four intervals at two biases. Check the actual evaluated section."""
        a, b = self.outer.interval_m(y_m)
        c, d = self.inner.interval_m(y_m)
        if not 0 < c < d < a < b < self.entrance_z_m:
            raise ValueError("Expected separate stripe intervals inside the mirror entrances")
        return 2*(b-a), 2*(d-c)

    def scaled(self, factor):
        f = scale_factor(factor)
        return DualStripeAnalyzer(self.mirror.scaled(f), f*self.entrance_z_m, f*self.center_y_m,
                                  self.outer.scaled(f), self.inner.scaled(f), f*self.drift_length_m)

    def assembly(self, *, outer: StripeCorrector, inner: StripeCorrector, share_mirror_supplies: bool):
        """Require physical stripe designs in the positive-z frame, never infer metal from widths."""
        if type(share_mirror_supplies) is not bool or any(type(p) is not StripeCorrector for p in (outer, inner)):
            raise TypeError("Specify both fabricated stripes and the mirror supply arrangement")
        pose = Placement(translation_m=(0., self.center_y_m, self.entrance_z_m))
        mounts = [Mount("positive", self.mirror, pose), Mount("negative", self.mirror, _OPPOSITE.compose(pose))]
        shared = []
        if share_mirror_supplies:
            shared.extend((("negative", k), ("positive", k))
                          for _, k in sorted(self.mirror.wiring("positive").inputs))
        for key, part in (("outer", outer), ("inner", inner)):
            mounts.extend((Mount(key, part), Mount(key+"_opposite", part, _OPPOSITE)))
            shared.append(((key+"_opposite", "bias"), (key, "bias")))
        return Assembly(tuple(mounts), shared=tuple(shared))
