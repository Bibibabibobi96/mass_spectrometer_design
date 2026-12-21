"""Independent references for multipole design, fields and finite conductors."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.components.multipole.design import (
    aperture_for_gap_m, gap_m, maximum_order, rod_limit_m,
)
from msdesign.components.multipole.layout import Segment, rod_body, transverse_gap_m
from msdesign.components.multipole.profiles import Ellipse, Equipotential, Round, equipotential_width
from msdesign.fields.drive import StaticDrive
from msdesign.fields.multipole import Harmonic, MultipoleField


@pytest.mark.parametrize("n", (2, 3, 4, 6, 11))
def test_regular_ring_and_cut(n):
    r, a = .002, .002/n
    segment = Segment("s", .001, .01)
    bodies = tuple(rod_body(n, i, .23, segment, r, Round(a)) for i in range(2*n))
    positions = np.array([b.placement.translation_m for b in bodies])
    assert np.array_equal(positions[:n, :2], -positions[n:, :2])
    np.testing.assert_allclose(np.linalg.norm(positions[:,:2], axis=1), r+a)
    gap = gap_m(n, r, a)
    np.testing.assert_allclose(np.linalg.norm(positions-np.roll(positions, 1, 0), axis=1), gap+2*a)
    assert rod_limit_m(n, r, gap_m=gap) == pytest.approx(a)
    assert aperture_for_gap_m(n, a, gap) == pytest.approx(r)
    assert transverse_gap_m(n, r, Ellipse(a, a)) == pytest.approx(gap)
    profile = Equipotential(n, r, .8*np.pi/(2*n), .006, 1e-8)
    edge = profile.contour.segments[0]
    u, v = edge.position_m(np.linspace(*edge.parameter_range, 1001)).T
    # The exact u at every v lies between the two displaced curves.
    lo, hi = [(((u+offset+1j*v)/r)**n).real for offset in (-1e-8, 1e-8)]
    assert np.max(lo) <= 1 <= np.min(hi)
    if n == 2:
        np.testing.assert_allclose(u, np.hypot(r, v), rtol=0., atol=1e-8)
    x, y = profile.front_m(1e-5)
    assert y**2/(2*(x-r)) == pytest.approx(profile.tip_curvature_radius_m, rel=1e-5)
    assert equipotential_width(n, r, v[-1], back_m=.006, tolerance_m=1e-8).half_angle_rad == pytest.approx(profile.half_angle_rad)


def test_historical_bare_octupole_and_infeasible_changes():
    assert maximum_order(.002, .0006, minimum_gap_m=0.) == 6
    assert gap_m(4, .002, .0006) == pytest.approx(.0007899538483)
    assert gap_m(7, .002, .0006) < 0
    assert rod_limit_m(4, .002, gap_m=0., outer_radius_m=.003) == pytest.approx(.0005)
    with pytest.raises(ValueError):
        rod_limit_m(4, .002, gap_m=.002)
    with pytest.raises(ValueError):
        Equipotential(2, .002, np.pi/4, .005, 1e-7)
    with pytest.raises(ValueError):
        Equipotential(3, .002, .24, .002, 1e-7)


def test_mixed_field_uses_signed_quadrature_and_one_force():
    modes = (Harmonic(1, StaticDrive(-2.)), Harmonic(3, StaticDrive(4.)))
    field = MultipoleField(2, 1., 0., 1., StaticDrive(3.), angle_rad=np.pi/4, additional=modes)
    x, y, z = point = (.2, -.3, .5)
    assert field.potential_v(point, 0.) == pytest.approx(6*x*y-2*x+4*(x**3-3*x*y*y))
    expected = [2-6*y-12*(x*x-y*y), -6*x+24*x*y, 0.]
    np.testing.assert_allclose(field.electric_v_m(point, 0.), expected)
    np.testing.assert_allclose(field.sample(point, 0.).electric_v_m, expected)
    with pytest.raises(ValueError):
        field.unit_electric_per_m(point)
    for n in (3, 4, 11):
        single = replace(field, order=n, additional=())
        reverse = (-x, -y, z)
        assert single.potential_v(reverse, 0.) == pytest.approx((-1)**n*single.potential_v(point, 0.))
        np.testing.assert_allclose(single.electric_v_m(reverse, 0.), (-1)**(n+1)*single.electric_v_m(point, 0.))
