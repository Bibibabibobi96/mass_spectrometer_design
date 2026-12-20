"""Prescribed high and low pressure sections of the rectilinear processor."""

from dataclasses import replace

from ...fields.gas import GasField
from ...geometry.placement import Placement
from ...geometry.shapes import box_faces
from ...physics.quantities import real64, vector


def dual_pressure(*, high, low, guide_end_m, hp_end_m, radius_m, query_min_m, query_max_m,
                  placement=Placement(), instance="ip"):
    """Local x advances from the guide into HP, then LP. The transverse edges are excluded."""
    guide, split, r = map(real64, (guide_end_m, hp_end_m, radius_m))
    lo, hi = vector(query_min_m, 3), vector(query_max_m, 3)
    if not (lo[0] <= guide < split < hi[0] and max(lo[1:]) <= -r < r <= min(hi[1:])):
        raise ValueError("Gas zones outside query extent")

    def section(name, interval, gases):
        faces = tuple(box_faces((interval, (-r, r), (-r, r)), placement, instance+"."+name))
        installed = tuple(replace(g, velocity_m_s=placement.vector(g.velocity_m_s)) for g in gases)
        region, = GasField.uniform(installed, faces=faces, zone=instance+"."+name).regions
        return replace(region, open_faces=faces[2:])

    outside, = GasField.uniform((), faces=box_faces(tuple(zip(lo, hi)), placement, instance)).regions
    return GasField((section("lp", (split, hi[0]), low), section("hp", (guide, split), high), outside))
