"""Static extraction checks independent of fitted exit populations."""

import numpy as np
import pytest

from msdesign.analysis.optics.focus import sample_focus
from msdesign.components.orthogonal_accelerator import axial_accelerator
from msdesign.components.orthogonal_accelerator.focusing import extraction_envelope, static_exit
from msdesign.components.orthogonal_accelerator.inverse import gap_lengths, two_gap_voltages
from msdesign.fields.drive import StaticDrive
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.axial import inverse_speed
from msdesign.tracing import trace_axial_reference


@pytest.mark.parametrize("charge", [1, -2])
def test_compact_fixed_work_voltage_and_signed_roots(charge):
    oa = axial_accelerator(edges_m=(0., .004, .034))
    particle = ion(100, charge)
    gain = 4371.2351565

    def designs(target, velocity=0.):
        return two_gap_voltages(oa, particle, birth_z_m=.002, birth_vz_m_s=velocity,
                                exit_energy_v=gain, exit_v=0., focus_m=target)

    def exit_at(volts, velocity, variable):
        return static_exit(oa, particle, potentials_v=volts, birth_z_m=.002, birth_vz_m_s=velocity,
                           birth_time_s=2e-6, variable=variable, order=3)

    volts, = designs(0.)
    assert np.sign(charge)*np.array(volts) == pytest.approx([4748.232329, 3994.237984, 0.], abs=1e-6)
    assert abs(exit_at(volts, 0., "position").focus.distance_m) < 1e-14
    response = exit_at(volts, 0., "velocity")
    a = particle.charge_to_mass_c_kg*(volts[0]-volts[1])/.004
    assert response.time_s[1] == pytest.approx(-1/a, rel=1e-13)
    assert response.focus.status == "none"
    assert exit_at(volts, 0., "birth_time").time_s[1] == 1.
    v = np.sqrt(.002*abs(particle.charge_to_mass_c_kg))
    moving = exit_at(volts, v, "position")
    assert moving.field_gain_v == pytest.approx(gain)
    assert moving.axial_energy_v[0] == pytest.approx(gain+.001, abs=1e-10)
    assert moving.focus.distance_m == pytest.approx(7.95761e-8, abs=1e-13)
    for speed in [v, -v]:
        corrected, = designs(0., speed)
        assert np.sign(charge)*np.array(corrected) == pytest.approx([4748.231457, 3994.236856, 0.], abs=1e-6)
        response = exit_at(corrected, speed, "position")
        assert response.axial_energy_v[0] == pytest.approx(gain, abs=1e-10)
        assert abs(response.focus.distance_m) < 1e-14
        assert len(designs(-.04, speed)) == 2
    with pytest.raises(ArithmeticError, match="precision"):
        two_gap_voltages(oa, particle, birth_z_m=.002, birth_vz_m_s=0.,
                          exit_energy_v=gain, exit_v=1e15, focus_m=0.)
    assert designs(-.1) == ()
    first, second = designs(-.04)
    assert first != second
    for candidate in first, second:
        assert exit_at(candidate, 0., "position").focus.distance_m == pytest.approx(-.04)


def test_second_order_dimensions_hold_fraction_not_absolute_birth():
    particle = ion(100, 1)
    volts = (100., 65., 20., 0.)
    args = dict(gaps_m=(.004, None, None), potentials_v=volts, birth_fraction=.5,
                birth_vz_m_s=0., drift_m=.02)
    assert gap_lengths(particle, **args, order=1).free_dimensions == 1
    design = gap_lengths(particle, **args, order=2)
    assert design.status == "unique"
    oa = axial_accelerator(edges_m=np.cumsum([0., *design.lengths_m]))
    exit = static_exit(oa, particle, potentials_v=volts, birth_z_m=.002, birth_vz_m_s=0.,
                       birth_time_s=0., variable="position", order=3)
    timing = exit.time_s + .02*inverse_speed(exit.speed_m_s)
    np.testing.assert_allclose(timing[1:3]/exit.time_s[1:3], 0., atol=1e-12)
    assert timing[3] != 0.


def test_affine_extremum_short_reversals_and_loss():
    particle = ion(100, 1)
    oa = axial_accelerator(edges_m=(0., .004, .009))
    volts = (100., 90., 0.)
    a = particle.charge_to_mass_c_kg*2500.
    k = np.sqrt(a/.0005)
    params = dict(potentials_v=volts, birth_z_m=.002, birth_vz_m_s=0., velocity_gradient_s_inv=k)
    band = extraction_envelope(oa, particle, z_interval_m=(.001, .003), **params)
    assert band.min_energy_z_m == pytest.approx(.0025)
    assert band.max_energy_z_m == .001 and band.upstream_clearance_m == pytest.approx(0., abs=1e-16)
    assert extraction_envelope(oa, particle, z_interval_m=(.0009, .003), **params).upstream_clearance_m < 0
    with pytest.raises(ValueError, match="upstream"):
        static_exit(oa, particle, potentials_v=volts, birth_z_m=.0009, birth_vz_m_s=-.0011*k,
                    birth_time_s=0., variable="velocity", order=1)
    theory = static_exit(oa, particle, **params, birth_time_s=1e-6, variable="position", order=3)
    h = np.array([-.00001, 0., .00001])
    xyz = np.zeros((3, 3))
    xyz[:, 2] = h
    births = ParticleRelease(species=particle, particle_id=[1, 2, 3], weight=np.ones(3),
                             position_m=xyz+[0., 0., .002], velocity_m_s=k*xyz, time_s=np.full(3, 1e-6))
    trace = trace_axial_reference(births, stop_s=1e-5,
                                  **oa.axial_inputs(drives={p.name: StaticDrive(v) for p, v in zip(oa.planes, volts)}))
    assert [turn.particle_id for turn in trace.turns] == [1]
    times = trace.observation.select(plane="exit_grid", direction=1).time_s
    np.testing.assert_allclose(times, np.polynomial.polynomial.polyval(h, theory.time_s), rtol=0., atol=2e-15)


def test_population_width_and_position_objectives_differ():
    slope, width = sample_focus([0., 1., 2.], [3., 1., 2.], [1., 1., .5], weights=[1., 2., 1.])
    assert slope.distance_m == pytest.approx(1.)
    assert width.distance_m == pytest.approx(-1/3)
