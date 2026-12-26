"""Independent Biot-Savart and orbit checks of the installed static sources."""

from math import pi, sqrt

import numpy as np
import pytest
from scipy.constants import mu_0

from msdesign.application.magnetics import field_map, magnetic_field, save_magnetic_map
from msdesign.fields.magnetic import circular_coil, straight_wire, superpose
from msdesign.fields.query import measure
from msdesign.fields.response import GridDomain
from msdesign.fields.samples import FieldStatus
from msdesign.geometry.placement import Placement
from msdesign.particles.release import ParticleRelease
from msdesign.physics.species import Species
from msdesign.store.codecs.grids import write_grid
from msdesign.tracing import trace_field


ROTATION = ((0, 0, 1), (0, 1, 0), (-1, 0, 0))


def test_placed_coil_against_axis_and_independent_current_integral():
    pose = Placement(ROTATION, (.02, .01, -.03))
    a, current = .01, -2.
    coil = circular_coil(a, current, turns=3, placement=pose)
    z = .005
    b = mu_0*3*current*a*a/(2*(a*a+z*z)**1.5)
    assert coil.sample(pose.position((0, 0, z)), 0).magnetic_t == pytest.approx((b, 0, 0))
    angle = np.arange(256)*2*pi/256
    loop = a*np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    tangent = np.cross((0., 0., 1.), loop)
    for point in ((.001, -.001, .005), (.007, .002, -.003)):
        delta = point-loop
        value = np.cross(tangent, delta)/np.linalg.norm(delta, axis=1)[:, None]**3
        expected = pose.vector(mu_0*3*current/2*value.mean(axis=0))
        observed = coil.sample(pose.position(point), 4.).magnetic_t
        np.testing.assert_allclose(observed, expected, rtol=2e-13)
    assert coil.sample(pose.position((a, 0, 0)), 0).status == FieldStatus.MISSING
    loop = circular_coil(1., 1.)
    # Both the dipole limit and the local straight-wire limit are prone to cancellation.
    assert loop.sample((1.e8, 0, 0), 0).magnetic_t[2] == pytest.approx(-mu_0*1.e-24/4, rel=1e-13, abs=0.)
    assert loop.sample((1., 0, 1.e-9), 0).magnetic_t[0] == pytest.approx(mu_0/(2*pi*1.e-9))
    with pytest.raises(ValueError):
        circular_coil(1., 1., turns=1.5)


def test_signed_segment_and_singular_support():
    wire = straight_wire(2., 3.)
    value = mu_0*3/(2*pi*sqrt(2))
    assert wire.sample((1, 0, 0), 0).magnetic_t == pytest.approx((0, value, 0))
    assert wire.sample((0, 0, 1), 0).status == FieldStatus.MISSING
    assert wire.sample((0, 0, 2), 0).magnetic_t.tolist() == [0., 0., 0.]
    assert wire.sample((0, 1, 2), 0).magnetic_t[0] == pytest.approx(-mu_0*3/(4*pi)*(3/sqrt(10)-1/sqrt(2)))
    pair = superpose(wire, straight_wire(2., -3.))
    assert pair.sample((1, 0, 0), 0).magnetic_t.tolist() == [0., 0., 0.]
    assert pair.sample((0, 0, 0), 0).status == FieldStatus.MISSING


def test_equatorial_orbit_and_magnet_exterior_only():
    # At r=1, the magnet contributes -1 T, the bias +0.5 T. Positive charge circles CCW.
    magnet = magnetic_field([dict(kind="sphere", radius_m=.5, magnetization_a_m=24/mu_0),
                             dict(kind="uniform", magnetic_t=(0., 0., .5))])
    assert magnet.sample((0, 0, 1), 0).magnetic_t.tolist() == pytest.approx((0, 0, 2.5))
    assert magnet.sample((0, 0, .4), 0).status == FieldStatus.OUTSIDE
    source = ParticleRelease(Species("test", 1., 1.), [27], [1.], [2.], [[1, 0, 0]], [[0, .5, 0]])
    result = trace_field(source, magnetic_field=magnet, duration_s=pi, max_step_s=.2)
    last = result.observation.end_for(27).last
    assert last.position_m == pytest.approx((0, 1, 0), abs=2e-10)
    assert last.velocity_m_s == pytest.approx((-.5, 0, 0), abs=2e-10)
    inward = ParticleRelease(source.species, [27], [1.], [2.], [[0, 0, 1]], [[0, 0, -1]])
    with pytest.raises(ValueError, match="magnetic field with status outside"):
        trace_field(inward, magnetic_field=magnet, duration_s=1., max_step_s=.3)


def test_installed_hdf5_map_intersection_preserves_missing_values(tmp_path):
    path = tmp_path / "B.h5"
    data = np.zeros((2, 2, 2, 3))
    data[..., 2], data[1, 1, 1] = .3, np.nan
    grid = GridDomain("coil", ((0., 1.),)*3, magnetic_t=data, placement=Placement(translation_m=(1, 0, 0)))
    write_grid(path, grid, frame="local", basis="v1")
    item = dict(path=str(path), frame="local", basis="v1", rotation=ROTATION, translation_m=(0, 0, 2))
    assert isinstance(magnetic_field([dict(kind="map", **item)]), GridDomain)
    field = magnetic_field([dict(kind="map", **item), dict(kind="uniform", magnetic_t=(0, 0, .2),
                                                            rotation=ROTATION)])
    result = measure(field, [(0, .5, 1), (1, 1, 0), (0, 0, 2)], 3., quantity="magnetic_t", condition="B")
    assert result.status.tolist() == ["valid", "missing", "outside"]
    assert result.values[0].tolist() == pytest.approx((.5, 0, 0))
    assert np.isnan(result.values[1:]).all()
    with pytest.raises(ValueError, match="mismatch"):
        field_map(**item)
    assert magnetic_field(()) is None


def test_export_requires_clear_cells_and_retains_installed_magnet(tmp_path):
    sphere = dict(kind="sphere", radius_m=.5, magnetization_a_m=24/mu_0, rotation=ROTATION)
    path = tmp_path/"magnet.h5"
    # All eight corners are valid even when the cell encloses the source.
    for source in (sphere, dict(kind="wire", length_m=1., current_a=1.),
                   dict(kind="coil", radius_m=.5, current_a=1.)):
        with pytest.raises(ValueError, match="clear"):
            save_magnetic_map(path, (source,), ((-1.,)*3, (1.,)*3), (2, 2, 2))
    bounds = ((1., 0., 0.), (2., 1., 1.))
    with pytest.raises(ValueError, match="nodes"):
        save_magnetic_map(path, (sphere,), bounds, (1000,)*3)
    item = save_magnetic_map(path, (sphere,), bounds, (2, 2, 2))
    grid = magnetic_field((item,))
    assert grid.placement == Placement() and item["frame"] == "lab"
    assert grid.sample((1., 0., 0.), 0.).magnetic_t.tolist() == pytest.approx((2., 0., 0.))
    with pytest.raises(FileExistsError):
        save_magnetic_map(path, (sphere,), bounds, (2, 2, 2))
