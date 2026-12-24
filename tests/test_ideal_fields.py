"""Cross-check analytical fields with geometry, energy and independently solved boundaries."""

from math import cos, erf, log, pi, sin, sqrt

import numpy as np
import pytest

from msdesign.components.multipole.effective import effective_energy_j, effective_force_n
from msdesign.fields.drive import RFDrive, StaticDrive
from msdesign.fields.grid import harmonic_interior
from msdesign.fields.harmonic import AxialQuadrupole, HarmonicMode
from msdesign.fields.multipole import MultipoleField
from msdesign.fields.plates import Plate
from msdesign.fields.samples import FieldStatus
from msdesign.fields.radial import RadialField
from msdesign.fields.response import GridDomain
from msdesign.geometry.placement import Placement
from msdesign.particles.release import ParticleRelease
from msdesign.physics.kinematics import circular_speed_m_s, kinetic_energy_j
from msdesign.physics.species import Species
from msdesign.tracing import trace_field
from msdesign.tracing.boundaries import Wall
from msdesign.tracing.snapshots import Snapshots


UNIT = Species("reference", 1., 1.)


def test_field_evidence_is_aligned_per_quantity_and_per_side():
    from dataclasses import replace
    from msdesign.analysis.fields.quality import compare_fields, interface_jump, potential_change_v
    from msdesign.fields.query import measure, measure_blocks
    from msdesign.fields.samples import Readings
    from msdesign.fields.electric import AxialField
    from msdesign.fields.query import RestrictedField
    from msdesign.geometry.shapes import ObservationPlane

    known = AxialField.from_potentials([0., 1., 2.], [3., 1., 1.])
    clipped = RestrictedField(known, (ObservationPlane.axial("stop", 1.),))
    for ax, status in [(clipped, ["valid", "outside"]), (AxialField(known.edges_m, known.ez_v_m), ["missing"]*2)]:
        row = measure(ax, [[0., 0., .5], [0., 0., 1.5]], 0., quantity="potential_v", condition="axial")
        assert row.status.tolist() == status
    assert known.potential_v([0., 0., .5], 0.) == 2.
    args = dict(quantity="electric_v_m", condition="interface")
    for sign, ez in ((-1., 2.), (1., 0.)):
        side = measure(known, [0., 0., 1.], 0., towards=(0., 0., sign), **args)
        assert side.side and side.values.tolist() == [0., 0., ez]
    with pytest.raises(ValueError):
        measure(known, [0., 0., 1.], 0., towards=(0., 0., 0.), **args)

    p = np.column_stack((np.linspace(1., 3., 13), np.zeros((13, 2))))
    field = RadialField(1., 4., 0., 3.)
    chunks = tuple(measure_blocks(field, p, np.arange(len(p)), quantity="potential_v",
                                  condition="sphere", block_size=5))
    assert [len(row.values) for row in chunks] == [5, 5, 3]
    assert chunks[-1].time_s.tolist() == [10, 11, 12]
    e = measure(field, p, 0., quantity="electric_v_m", condition="sphere")
    assert potential_change_v(e)[-1] == pytest.approx(8/3, abs=.02)
    with pytest.raises(ValueError):
        potential_change_v(replace(e, time_s=np.arange(len(p))))
    a = Readings("potential_v", "A", p[:5], 0., [0., 1., 3., np.nan, np.nan],
                 ["valid"]*3+["outside", "missing"])
    b = replace(a, values=[1., 0., np.nan, 0., np.nan], status=["valid"]*2+["solid", "valid", "outside"])
    delta = compare_fields(a, b, weights=[1, 3, 5, 1, 2], probabilities=[.75])
    assert delta.mean == -.5 and delta.rms == 1 and delta.quantiles[0] == 1
    np.testing.assert_equal(delta.signed, -compare_fields(reference=b, candidate=a).signed)
    assert delta.only_left[2] and delta.only_right[3] and delta.changed_status[4]
    assert compare_fields(a, b, gauge_v=-1., gauge_basis="supply platform").signed[1] == 0.
    for bad in (replace(b, time_s=1.), replace(b, positions_m=p[1:6])):
        with pytest.raises(ValueError):
            compare_fields(a, bad)
    with pytest.raises(ValueError):
        compare_fields(a, b, gauge_v=1.)
    with pytest.raises(ValueError):
        replace(a, status="valid")
    raw = replace(e, source="raw", side="left")
    jump, tangent = interface_jump(raw, replace(raw, side="right", values=raw.values+[1, 2, 0]), (1, 0, 0))
    np.testing.assert_allclose(jump, 1.)
    np.testing.assert_allclose(tangent, np.tile([0, 2, 0], (len(p), 1)))
    with pytest.raises(ValueError):
        interface_jump(raw, replace(raw, side="right", source="recovered"), (1, 0, 0))


def test_axial_magnetic_parity_flux_and_force_do_not_project_raw_inputs():
    from dataclasses import replace
    from msdesign.analysis.fields.quality import flux, lorentz_force_n
    from msdesign.fields.samples import Readings
    from msdesign.fields.symmetry import mapped_residual, symmetry_parts
    from msdesign.geometry.symmetry import Isometry

    r = Isometry(np.diag([-1., 1., 1.]))
    p = np.vstack((np.eye(3), -np.eye(3)))
    b = Readings("magnetic_t", "crossed", p, 0., np.tile([1., 0., 2.], (6, 1)))
    e = replace(b, quantity="electric_v_m", values=np.tile([-2., 0., 1.], (6, 1)))
    other = replace(b, positions_m=r.position(p), values=b.values*[1., -1., -1.])
    np.testing.assert_array_equal(mapped_residual(b, other, r), 0.)
    matched, broken = symmetry_parts(b, replace(other, values=b.values), r)
    np.testing.assert_array_equal(matched+broken, b.values)
    np.testing.assert_array_equal(broken[:, 2], 2.)
    np.testing.assert_array_equal(lorentz_force_n(e, b, velocity_m_s=np.tile([0, 1, 0], (6, 1)),
                                                 charge_c=-1.), 0.)
    assert flux(b, p) == 0. and flux(replace(e, values=2*p), p) == 12.
    with pytest.raises(ValueError):
        symmetry_parts(b, other, Isometry([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    delayed = replace(e, positions_m=r.position(p), time_s=5e-7, values=e.values*[1., -1., -1.])
    np.testing.assert_array_equal(mapped_residual(e, delayed, r, sign=-1, shift_s=5e-7), 0.)
    with pytest.raises(ValueError):
        mapped_residual(e, delayed, r, sign=-1)
    u = replace(e, quantity="potential_v", values=7.+p[:, 0])
    opposite = replace(u, positions_m=r.position(p), values=7.-p[:, 0])
    kept, lost = symmetry_parts(u, opposite, r, sign=-1, offset=StaticDrive(14.))
    np.testing.assert_array_equal(kept, u.values)
    np.testing.assert_array_equal(lost, 0.)
    with pytest.raises(ValueError):
        symmetry_parts(u, opposite, r, offset=StaticDrive(14.))
    from scipy.spatial.transform import Rotation
    from msdesign.components.multipole import round_rods
    pose = Placement(Rotation.from_rotvec([.2, .9, -.4]).as_matrix(), [.023, .053, .041])
    relation = round_rods(3, .003, .0015, 0., .028).half_turn(pose, common_v=7.)
    turn = relation.transform
    opposite = replace(opposite, positions_m=turn.position(p))
    _, lost = symmetry_parts(u, opposite, turn, sign=relation.sign, offset=relation.offset)
    np.testing.assert_array_equal(lost, 0.)
    shift = Isometry(np.eye(3), [0., 0., 1e-17])
    with pytest.raises(ValueError, match="involution"):
        symmetry_parts(u, replace(u, positions_m=shift.position(p)), shift)


def test_temporal_and_spatial_resolution_have_independent_support():
    from msdesign.analysis.fields.quality import sampled_minima
    from msdesign.analysis.fields.harmonics import temporal_harmonics
    from msdesign.analysis.selection import meets_limit
    from msdesign.analysis.uncertainty import resolved_sign

    t = np.linspace(0., 1., 49)**1.2
    phase = 4*pi*t
    ac = np.cos(phase)[:, None]*[1., 0.] + np.sin(2*phase)[:, None]*[0., 2.]
    s = temporal_harmonics(t, phase, 3.+ac, orders=(1, 2))
    np.testing.assert_allclose(s.rms_ac, np.sqrt([.5, 2.]))
    assert np.max(abs(s.residual)) < 1e-13
    with pytest.raises(ValueError):
        temporal_harmonics(t, phase, ac, orders=(14,))
    x = sampled_minima([0., 1., .01, 1., np.nan, .1, 1.], tolerance=.02)
    assert x.indices[:, 0].tolist() == [0, 2, 5]
    assert x.bounded.tolist() == [False, True, False]
    assert x.within_tolerance.tolist() == [True, True, False]
    # DC bias shifts the instantaneous zero without shifting the AC minimum.
    y, x = np.mgrid[-2:3, -2:3]
    rf = np.stack((x, -y), axis=-1)[None]*np.cos(phase)[:, None, None, None]
    series = rf+[1., 0.]
    spectrum = temporal_harmonics(t, phase, series, orders=(1,))
    for grid, col in ((series[0], 1), (spectrum.rms_ac, 2)):
        centers = sampled_minima(np.linalg.norm(grid, axis=-1), tolerance=1e-12)
        assert centers.indices.tolist() == [[2, col]] and centers.within_tolerance.all()
    assert resolved_sign(.00012, error=.0002) is None
    assert meets_limit(.00012, direction="max", limit=.0005, error=.0002)


@pytest.mark.parametrize("axis", [None, (0., 0., 1.)])
def test_radial_reference_orbit_and_finite_domain(axis):
    # At r=2 both capacitors exert a unit inward acceleration.
    voltage = 3. if axis is None else 2*log(4)
    field = RadialField(1., 4., 0., voltage, center_m=(1., -1., 2.), axis=axis)
    for r, v in [(1., 0.), (2., 2. if axis is None else 2*log(2)), (4., voltage)]:
        assert field.potential_v([1., r-1., 2.], 0.) == pytest.approx(v)
    assert field.sample([1., -1., 2.], 0.).status is FieldStatus.OUTSIDE
    with pytest.raises(ValueError):
        field.potential_v([1., 4., 2.], 0.)
    e = field.sample([3., -1., 2.], 0.).electric_v_m
    assert e == pytest.approx([-1., 0., 0.])
    assert circular_speed_m_s(UNIT, 2., e[0]) == pytest.approx(sqrt(2))
    with pytest.raises(ValueError, match="inward"):
        circular_speed_m_s(UNIT, 2., -e[0])
    source = ParticleRelease(UNIT, [71], [1.], [0.], [[3., -1., 2.]], [[0., sqrt(2), 0.]])
    period = 2*pi*sqrt(2)
    result = trace_field(source, field, duration_s=period, max_step_s=.25, retain_dense=True)
    t = np.linspace(0., period, 17)
    frames = Snapshots.from_motion(result, t, velocity_side="before")
    expected = np.stack((1+2*np.cos(t/sqrt(2)), -1+2*np.sin(t/sqrt(2)), 2+0*t), axis=-1)
    np.testing.assert_allclose(frames.position_m[:, 0], expected, atol=3e-9, rtol=0.)
    np.testing.assert_allclose(kinetic_energy_j(UNIT, frames.velocity_m_s[:, 0]), 1., atol=3e-9, rtol=0.)
    # An explicit wall on the inner radius stops a radial fall. No inferred material.
    source = ParticleRelease(UNIT, [73], [1.], [0.], [[3., -1., 2.]], [[0., 0., 0.]])
    wall = Wall(field.faces[0], "electrode", "stop")
    # Integrate dr/speed, substituting r=2 cos^2(u) or r=2 exp(-u^2).
    arrival = .5+pi/4 if axis is None else sqrt(pi)*erf(sqrt(log(2)))
    for step in (.0375, .01875):
        result = trace_field(source, field, duration_s=2., max_step_s=step, boundaries=(wall,))
        hit, = result.contacts
        assert hit.incident.time_s == pytest.approx(arrival, abs=1e-11)
        assert hit.incident.position_m == pytest.approx([2., -1., 2.], abs=2e-12)
        assert kinetic_energy_j(UNIT, hit.incident.velocity_m_s) == pytest.approx(
            2. if axis is None else 2*log(2), abs=3e-10)


def test_manufactured_gradients_and_boundary_only_convergence():
    polynomial = AxialQuadrupole(.6, 1., 2., -3., 4.)
    mode = HarmonicMode(2., 1., 3.)
    plate = Plate(1., 1., 0., 4.)
    for field in (polynomial, mode):
        p = np.array([.3, .6, .7])
        h = 2e-6
        gradient = [(field.reference(p+d)[0]-field.reference(p-d)[0])/(2*h) for d in h*np.eye(3)]
        assert field.sample(p, 0.).electric_v_m == pytest.approx(-np.array(gradient), abs=4e-10)
    points = [[0., 0., 0.], [.7, .2, .4], [.2, .3, 1.]]
    v, e = AxialQuadrupole(.6, 1., 0., 0., 4.).reference(points)
    expected, vector = plate.reference(points, axis=2)
    np.testing.assert_allclose(v, expected)
    np.testing.assert_allclose(e, np.broadcast_to(vector, e.shape))
    errors, interpolation = [], []
    for n in (9, 17, 33):
        grid = np.stack(np.meshgrid(*([np.linspace(0., 1., n)]*3), indexing="ij"), axis=-1)
        for field in (polynomial, mode):
            potential, vectors = field.reference(grid)
            boundary = potential.copy()
            interior = np.s_[1:-1, 1:-1, 1:-1]
            boundary[interior] = np.nan
            error = np.max(abs(harmonic_interior(boundary)-potential[interior]))
            if field is polynomial:
                assert error < 1e-12
            else:
                errors.append(error)
                # Check the map away from nodes, separately from the boundary solver.
                atlas = GridDomain("mode", (np.linspace(0., 1., n),)*3, vectors)
                point = (.31, .46, .72)
                actual = atlas.sample(point, .25).electric_v_m
                interpolation.append(np.linalg.norm(actual-mode.reference(point)[1]))
    assert 3.5 < errors[0]/errors[1] < 4.5 and 3.5 < errors[1]/errors[2] < 4.5
    assert interpolation[0] > interpolation[1] > interpolation[2] > 0.
    assert HarmonicMode(900., 1., 3.).reference((0, 0, 1))[0] == 3.


@pytest.mark.parametrize("order", [1, 2, 3, 4, 6])
def test_multipole_phase_pose_and_effective_action_are_distinct(order):
    from msdesign.fields.query import measure

    pose = Placement([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [3., 2., 1.])
    field = MultipoleField(order, 2., 0., 3., RFDrive(8., 2.), placement=pose)
    angle = pi/(3*order)
    point = pose.position((cos(angle), sin(angle), 1.))
    assert field.potential_v(point, 0.) == 0.
    assert field.potential_v(point, .125) == pytest.approx(4*.5**order)
    peak = 4*order*.5**(order-1)
    expected = pose.vector((-peak*cos((order-1)*angle), peak*sin((order-1)*angle), 0.))
    assert field.sample(point, .125).electric_v_m == pytest.approx(expected)
    energy = peak**2/(4*(4*pi)**2)
    assert effective_energy_j(field, UNIT, point) == pytest.approx(energy)
    force = -2*(order-1)*energy*pose.vector((cos(angle), sin(angle), 0.))
    assert effective_force_n(field, UNIT, point) == pytest.approx(force)
    outside = pose.position((2., 0., 1.))
    assert field.sample(outside, .125).status is FieldStatus.OUTSIDE
    batch = measure(field, [point, outside, point], [.125, .125, 0.], quantity="electric_v_m", condition="rf")
    assert batch.status.tolist() == ["valid", "outside", "valid"]
    np.testing.assert_allclose(batch.values[0], expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_equal(batch.values[2], np.zeros(3))
    with pytest.raises(ValueError):
        field.potential_v(outside, .125)
    for drive in (StaticDrive(8.), RFDrive(8., 2., stop_s=.5)):
        with pytest.raises(ValueError):
            effective_energy_j(MultipoleField(order, 2., 0., 3., drive), UNIT, (1., 0., 1.))
