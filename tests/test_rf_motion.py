"""Independent analytic, finite-aperture and original-population RF references."""

from dataclasses import replace
from math import cos, cosh, pi

import numpy as np
import pytest
from scipy.optimize import brentq

from msdesign.analysis.beam.acceptance import Outcomes
from msdesign.analysis.fields.harmonics import Ring, angular_harmonics
from msdesign.analysis.curves import level_intervals
from msdesign.analysis.optics.periodic import carrier_fit, stability
from msdesign.analysis.fields.quality import electric_work_j
from msdesign.components.multipole.filtering import (
    aperture_frequency_limit_m_s, filter_setting, mass_response, mass_window_kg_c, operating_voltages_v,
)
from msdesign.components.multipole.stability import (
    cycle_stability, first_margin, first_tip, mathieu_parameters, quadrupole_maps, stability_band,
)
from msdesign.fields.drive import RFDrive, SampledDrive, StaticDrive, SumDrive
from msdesign.fields.multipole import MultipoleField
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C, Species
from msdesign.tracing import trace_field
from msdesign.tracing.boundaries import Limit

UNIT = Species("reference", 1., 1.)
TH = ATOMIC_MASS_KG/ELEMENTARY_CHARGE_C


def test_first_region_reference_and_inverse():
    assert first_tip() == pytest.approx((.236994, .705996), abs=6e-7)
    assert stability_band(0.).q_leave == pytest.approx(.908046, abs=1.e-6)
    assert first_margin([0., .3], [-.3, .7])[0] > 0
    assert first_margin(.3, .7) < 0
    spec = dict(aperture_m=.004, frequency_hz=2e6)
    assert mass_window_kg_c(**spec, rf_peak_v=30., dc_v=0.)[1] == np.inf
    for charge in (-1, 1):
        particle = ion(100., charge)
        peak, dc, band = filter_setting(particle, **spec, stability_resolution=100)
        assert peak == pytest.approx(460.659, abs=.001)
        assert dc*charge == pytest.approx(76.738, abs=.001)
        assert band.resolution == pytest.approx(100.)
        edges = mass_window_kg_c(**spec, rf_peak_v=peak, dc_v=dc)
        np.testing.assert_allclose(np.array(edges)/TH, [99.5, 100.5], rtol=1.e-12)
        point = mathieu_parameters(particle, **spec, rf_peak_v=peak, dc_v=dc)
        coordinates = dict(a_x=point.a_x, q_x=point.q_x)
        assert operating_voltages_v(particle, **spec, **coordinates) == pytest.approx((peak, dc))
        limit = aperture_frequency_limit_m_s(particle, **coordinates, rf_limit_v=peak, dc_limit_v=80.)
        assert limit/.004 == pytest.approx(2e6)
        assert limit/4e6 == pytest.approx(.002)
        assert point.y[1] == pytest.approx(charge*band.center_q)
        drive = SumDrive((StaticDrive(dc), RFDrive(peak, 2.e6, waveform="cosine")))
        result = cycle_stability(particle, drive, aperture_m=.004, start_s=.123e-6,
                                 period_s=5.e-7, max_step_s=3.e-8, error=1.e-9)
        assert all(v.status == "stable" for v in result)
    with pytest.raises(ValueError):
        stability_band(.168)


def test_local_quadrupole_strength_can_cross_the_nominal_stability_edge():
    # A pure quadrupole rotated relative to the sampling axes, plus common voltage.
    for radius in (.0004, .0006):
        ring = Ring((.01, 0., 0.), radius, 32, x_axis=(0., 1., 0.), y_axis=(0., 0., 1.))
        _, y, z = ring.positions_m.T
        for peak, mass, inside in ((500., 100, True), (530., 100, False), (530., 524, True)):
            v = 4000 + peak*2*y*z/.002**2
            response = angular_harmonics(ring, v, max_order=6, time_s=0., condition="peak")
            point = mathieu_parameters(ion(mass, 1), aperture_m=radius, frequency_hz=3.7e6,
                                       dc_v=0., rf_peak_v=response.amplitude_v[1])
            assert (first_margin(0., point.q_x) > 0) == inside


def test_digital_boundary_and_phase_with_tail():
    cutoff = 2*(brentq(lambda x: cos(x)*cosh(x)+1, 1., 2.)/pi)**2
    assert cutoff == pytest.approx(.712494, abs=1e-6)
    args = dict(aperture_m=1., start_s=.27, period_s=1., max_step_s=.03)
    for dq, state in ((-1e-5, "stable"), (0., "unresolved"), (1.e-5, "unstable")):
        v = (cutoff+dq)*pi**2
        d = SampledDrive([0., .5, 1.], [v, -v, v], 0., 0., None, "hold", "reject", 10)
        pair = cycle_stability(UNIT, d, **args, error=1.e-10)
        assert [x.status for x in pair] == [state]*2
    for wave in (d, replace(d, interpolation="linear"), RFDrive(1., 1.)):
        accelerated = quadrupole_maps(UNIT, wave, **args, duration_s=4.37)
        direct = quadrupole_maps(UNIT, wave, **(args | {"period_s": None}), duration_s=4.37)
        np.testing.assert_allclose(accelerated, direct, atol=1e-8)
    for invalid in (RFDrive(1., 1.1), RFDrive(1., 1., stop_s=4.)):
        with pytest.raises(ValueError):
            cycle_stability(UNIT, invalid, **args, error=1e-9)
    assert stability(np.eye(2), error=0).status == "periodic"
    assert stability([[1, 1], [0, 1]], error=0).status == "linear_growth"
    assert stability(np.eye(2)*2, error=1.e-6).status == "unresolved"


def test_mid_cycle_exit_and_resolution_bounds():
    # One full harmonic period returns x to zero but crosses the aperture on the way.
    d = StaticDrive(.5)
    source = ParticleRelease(UNIT, [17], [1.], [0.], [[0., 0., 0.]], [[2., 0., 0.]])
    m, _ = quadrupole_maps(UNIT, d, aperture_m=1., start_s=0., duration_s=2*pi, max_step_s=.1)
    assert abs(m[0, 1]) < 1.e-10
    field = MultipoleField(2, 1., -1., 1., d)
    result = trace_field(source, field, duration_s=2*pi, max_step_s=.05, boundaries=(Limit(field.faces[2]),))
    assert result.observation.ends[0].last.time_s == pytest.approx(pi/6)
    missed = Outcomes(source=source, passed_ids=[], failed_ids=[17], pending_ids=[], missing_ids=[])
    passed = replace(missed, passed_ids=[17], failed_ids=[])
    curve = mass_response([1., 2., 3.], [missed, passed, missed], scan="settings")
    assert curve.peak(background=0.).width == 1.
    assert level_intervals(np.arange(8.), [1, 0, 1, 1, 0, .5, 0, 1], level=.5) == (
        (None, .5), (1.5, 3.5), (5., 5.), (6.5, None))
    pending = replace(missed, pending_ids=[17], failed_ids=[])
    species = mass_response([1., 2.], [pending, missed], scan="species")
    assert species.leakage(target_row=0, interference_row=1, incident_ratio=2.) == (0., 0.)
    with pytest.raises(ValueError):
        species.leakage(target_row=1, interference_row=-1, incident_ratio=2.)
    with pytest.raises(ValueError):
        mass_response([1., 2., 3.], [missed, passed, pending], scan="settings").peak(background=0.)


def test_time_alias_and_work():
    t = np.linspace(0., 1., 101)
    p = 4*pi*t
    y = 2*t+3*np.cos(p)-4*np.sin(p)
    fit = carrier_fit(t, p, y)
    np.testing.assert_allclose(fit, [1., 2., 3., -4., 0.], atol=1.e-12)
    with pytest.raises(ValueError):
        carrier_fit(t, p*100, y)
    x = np.column_stack((t, t, t))
    np.testing.assert_allclose(electric_work_j(-2., x, x), -3*t**2)


def test_slow_motion_scaling_and_quench():
    from msdesign.components.multipole.effective import adiabaticity, depth_j, turning_radius_m
    from msdesign.components.multipole.transport import carrier_cycles, transit_cycles
    count = transit_cycles(ion(100, 1), length_m=.15, axial_energy_j=10*ELEMENTARY_CHARGE_C, frequency_hz=2e6)
    assert count == pytest.approx(68.29, abs=.01)
    from msdesign.physics.kinematics import micromotion
    rf = RFDrive(2., 1.)
    a = MultipoleField(3, 1., 0., 1., rf)
    b = replace(a, drive=RFDrive(3., 1.5))
    assert depth_j(a, UNIT) == pytest.approx(depth_j(b, UNIT))
    assert turning_radius_m(a, UNIT, depth_j(a, UNIT)/16) == pytest.approx(.5)
    assert adiabaticity(a, UNIT, .5) == pytest.approx(1.5*adiabaticity(b, UNIT, .5))
    assert carrier_cycles(replace(rf, stop_s=.5), [0., .6], [1., 2.]) == pytest.approx([.5, 0.])
    dx, dv, energy = micromotion(UNIT, cosine_v_m=[1, 0, 0], sine_v_m=[0, 1, 0],
                                 frequency_hz=1/(2*pi), phase_rad=0.)
    assert dx.tolist() == [-1., 0., 0.] and dv.tolist() == [0., -1., 0.] and energy == .5
