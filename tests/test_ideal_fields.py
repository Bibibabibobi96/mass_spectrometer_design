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
from msdesign.fields.query import FieldStatus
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
    with pytest.raises(ValueError):
        field.potential_v(outside, .125)
    for drive in (StaticDrive(8.), RFDrive(8., 2., stop_s=.5)):
        with pytest.raises(ValueError):
            effective_energy_j(MultipoleField(order, 2., 0., 3., drive), UNIT, (1., 0., 1.))
