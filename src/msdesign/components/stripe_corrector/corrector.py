"""One electrical stripe with an explicitly chosen conductor topology."""
from dataclasses import dataclass

from ...fields.wiring import Wiring
from ...geometry.curves import Path
from ...geometry.electrodes import Body, Electrode, facing_plates
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Extrude, Moved
from ...physics.quantities import real64, vector
from .profile import NormalizedProfile, StripeProfile


@dataclass(frozen=True)
class StripeCorrector:
    geometric_inputs_only = True
    suggested_metrics = (
        ("correction", ("slow_gradient", "transverse_field", "supply_response")),
    )

    @property
    def measurement_sites(self):
        spans = self.outline.segments
        layout = "/".join(type(s).__name__ for s in spans)
        return {("edge", str(i), layout): Section(Placement(translation_m=(0., *s.position_m(s.parameter_range[0]))))
                for i, s in enumerate(spans)}

    outline_yz: Path | StripeProfile | NormalizedProfile
    gap_m: float
    plate_thickness_m: float
    slot_y_m: tuple[float, float] | None = None

    planes = ()

    def __post_init__(self):
        self.outline.require_loop()
        for name in ("gap_m", "plate_thickness_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Specify positive opening and plate thickness")
            object.__setattr__(self, name, value)
        if self.slot_y_m is not None:
            start, end = vector(self.slot_y_m, 2)
            if start >= end:
                raise ValueError("Slot limits must be ordered")
            object.__setattr__(self, "slot_y_m", (start, end))

    @property
    def frames(self):
        return {"profile_origin": Placement()}

    @property
    def outline(self):
        """An explicit profile source selects straight end joins. A CAD path stands alone."""
        source = self.outline_yz
        if isinstance(source, NormalizedProfile):
            source = source.resolve()
        return source if type(source) is Path else source.outline()

    @property
    def electrodes(self):
        if self.slot_y_m is None:
            return facing_plates(self.outline, gap_m=self.gap_m,
                                 thickness_m=self.plate_thickness_m, group="bias")
        span = self.gap_m + 2*self.plate_thickness_m
        pose = Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)), (-span/2, 0., 0.))
        stock = Body("strip", Extrude(self.outline, span), pose)
        lo, hi = stock.bounds_m
        start, end = self.slot_y_m
        if not lo[1] < start < end < hi[1]:
            raise ValueError("A slotted conductor requires a bridge at both ends")
        cut = Box(self.gap_m, end-start, hi[2]-lo[2])
        tool = Moved(cut, Placement(translation_m=(0., (start+end)/2, lo[2])))
        metal = Boolean("difference", Moved(stock.shape, pose), (tool,))
        return (Electrode(Body("strip", metal), "bias"),)

    def wiring(self, instance):
        return Wiring.direct(instance, ("bias",))
