"""Prescribed high and low pressure sections of the rectilinear processor."""

from dataclasses import replace

from ...fields.gas import GasField
from ...geometry.placement import Placement
from ...geometry.shapes import box_faces
from ...physics.quantities import vector


def dual_pressure(*, high, low, edges_m, half_widths_m, query_min_m, query_max_m,
                  placement=Placement(), instance="ip"):
    """Local x advances through HP and then LP. The transverse edges are excluded."""
    start, split, stop = vector(edges_m, 3)
    y, z = vector(half_widths_m, 2)
    lo, hi = vector(query_min_m, 3), vector(query_max_m, 3)
    if not (lo[0] <= start < split < stop <= hi[0] and lo[1] <= -y < y <= hi[1] and lo[2] <= -z < z <= hi[2]):
        raise ValueError("Gas zones outside query extent")

    def section(name, interval, gases):
        faces = tuple(box_faces((interval, (-y, y), (-z, z)), placement, instance+"."+name))
        installed = tuple(replace(g, velocity_m_s=placement.vector(g.velocity_m_s)) for g in gases)
        region, = GasField.uniform(installed, faces=faces, zone=instance+"."+name).regions
        return replace(region, open_faces=faces[2:])

    outside, = GasField.uniform((), faces=box_faces(tuple(zip(lo, hi)), placement, instance)).regions
    return GasField((section("lp", (split, stop), low), section("hp", (start, split), high), outside))
