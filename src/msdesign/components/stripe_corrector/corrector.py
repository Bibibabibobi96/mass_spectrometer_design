"""One electrical stripe with an explicitly chosen conductor topology."""
from dataclasses import dataclass
from functools import cached_property

from ...fields.wiring import Wiring
from ...geometry.electrodes import facing_plates
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...physics.quantities import real_fields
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

    profile: StripeProfile | NormalizedProfile
    gap_m: float
    plate_thickness_m: float
    start_bridge_m: float = 0.
    end_bridge_m: float = 0.
    extend_start_m: float = 0.
    extend_end_m: float = 0.
    planes = ()

    def __post_init__(self):
        if not isinstance(self.profile, (StripeProfile, NormalizedProfile)):
            raise TypeError("Specify two parametric stripe edges")
        real_fields(self, "gap_m", "plate_thickness_m", "start_bridge_m", "end_bridge_m",
                    "extend_start_m", "extend_end_m")
        self.electrodes

    @property
    def frames(self):
        return {"profile_origin": Placement()}

    @cached_property
    def physical_profile(self):
        source = self.profile.resolve() if isinstance(self.profile, NormalizedProfile) else self.profile
        return source.extended(before_m=self.extend_start_m, after_m=self.extend_end_m)

    @cached_property
    def outline(self):
        return self.physical_profile.outline()

    @cached_property
    def electrodes(self):
        return facing_plates(self.outline, gap_m=self.gap_m, thickness_m=self.plate_thickness_m,
                             group="bias", name="strip" if self.start_bridge_m or self.end_bridge_m else "",
                             start_bridge_m=self.start_bridge_m, end_bridge_m=self.end_bridge_m)

    def interval_m(self, y_m):
        """Axial interval available through the gap, excluding either physical bridge."""
        profile = self.physical_profile
        lo, hi = profile.lower.control_points_m[0][0], profile.lower.control_points_m[-1][0]
        if ((self.start_bridge_m and y_m <= lo+self.start_bridge_m)
                or (self.end_bridge_m and y_m >= hi-self.end_bridge_m)):
            raise ValueError("Stripe bridge obstructs the channel at this section")
        return profile.interval_m(y_m)

    def wiring(self, instance):
        return Wiring.direct(instance, ("bias",))
