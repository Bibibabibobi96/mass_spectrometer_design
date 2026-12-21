from math import pi

import numpy as np
import pytest

from msdesign.geometry.centerline import Centerline
from msdesign.geometry.curves import Arc, BSplineCurve, Helix, Line, Path, Polynomial


def test_turn_and_return_have_distinct_stations_and_minimal_rotation():
    u = Centerline(Path((Line((0, 0), (1, 0)), Arc((1, 1), 1, -pi/2, pi), Line((1, 2), (0, 2)))))
    assert u.length_m == pytest.approx(pi+2)
    s = u.project_m((2.1, 1, 0), interval_m=(0, u.length_m))
    assert s == pytest.approx(1+pi/2)
    assert u.parameter_at(s, side="left") == pytest.approx((1, .5))
    assert u.tangent_curvature(1., side="left")[1] == 0.
    assert u.tangent_curvature(1., side="right")[1] == pytest.approx(1.)
    frame = u.frame(u.length_m, initial_x=(0, 1, 0))
    np.testing.assert_allclose(frame.rotation.T, [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], atol=2e-15)
    with pytest.raises(ValueError, match="Ambiguous"):
        u.project_m((.5, 1, 0), interval_m=(0, u.length_m))
    assert u.project_m((.5, 1, 0), interval_m=(0, 1)) == .5
    with pytest.raises(ValueError, match="Ambiguous"):
        u.project_m((1, 1, 0), interval_m=(1., 1.+pi))
    extending = Centerline(Path((*u.path.segments, Line((0, 2), (1, 1)))))
    assert extending.project_m((1, 1, 0), interval_m=(0., extending.length_m)) == extending.length_m
    points = u.polyline_m(deflection_m=.01)
    np.testing.assert_array_equal(points[[0, -1]], [[0, 0, 0], [0, 2, 0]])
    assert len(points) > 4
    with pytest.raises(ValueError, match="corner"):
        Centerline(Path.polygon((0, 0), (1, 0), (1, 1))).frame(1.5, initial_x=(0, 1, 0))


def test_spatial_helix_and_signed_inflection_do_not_flip_axes():
    h = Helix(.01, .02, 2, -1)
    curve = Centerline(Path((h,)))
    length = 2*np.hypot(.02, .02*pi)
    start = curve.frame(0., initial_x=(1, 0, 0))
    end = curve.frame(length, initial_x=(1, 0, 0), roll_rad=-4*pi*.04/length)
    np.testing.assert_allclose(start.rotation, end.rotation, atol=1e-10)
    assert curve.project_m(h.position_m(1.25), interval_m=(0, length)) == pytest.approx(length*.625)
    assert curve.parameter_at(length*.625, side="right") == pytest.approx((0, 1.25))
    assert curve.tangent_curvature(length, side="left")[1] == pytest.approx(h.curvature_m_inv)
    for segment in (Polynomial((0., 0., 0., 1.), -1., 1.),
                    BSplineCurve(degree=3, knots=(0.,)*4+(1.,)*4,
                                 control_points_m=((-1, -1), (-1/3, 1), (1/3, -1), (1, 1)))):
        path = Centerline(Path((segment,)))
        pose = path.frame(path.length_m/2, initial_x=(0, 0, 1))
        np.testing.assert_allclose(pose.translation_m, 0., atol=1e-13)
        np.testing.assert_allclose(pose.rotation.T, [[0, 0, 1], [0, -1, 0], [1, 0, 0]], atol=1e-13)
