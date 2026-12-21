"""One electrical stripe with an explicitly chosen conductor topology."""
from dataclasses import dataclass

from ...fields.wiring import Wiring
from ...geometry.curves import Path
from ...geometry.electrodes import Body, Electrode, facing_plates
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Extrude, Moved
from ...physics.quantities import real64, vector


@dataclass(frozen=True)
class StripeCorrector:
    outline_yz: Path
    gap_m: float
    plate_thickness_m: float
    slot_y_m: tuple[float, float] | None = None
    planes = ()

    def __post_init__(self):
        self.outline_yz.require_loop()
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
    def electrodes(self):
        if self.slot_y_m is None:
            return facing_plates(self.outline_yz, gap_m=self.gap_m,
                                 thickness_m=self.plate_thickness_m, group="bias")
        span = self.gap_m + 2*self.plate_thickness_m
        pose = Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)), (-span/2, 0., 0.))
        stock = Body("strip", Extrude(self.outline_yz, span), pose)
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
