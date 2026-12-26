"""Prescribed baths, encounters and independent products. SI units throughout."""

from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest

from msdesign.analysis.beam.transport import collision_work_j, cooling, drift, energy_balance, thermal_spread
from msdesign.components.ionization_cell import AperturedTube
from msdesign.components.ionization_cell.ionization import VolumeSource
from msdesign.components.ion_processor import dual_pressure
from msdesign.fields.multipole import MultipoleField
from msdesign.fields.drive import RFDrive
from msdesign.fields.gas import AxialGas, GasField
from msdesign.fields.query import Region
from msdesign.fields.samples import FieldStatus, GasSample
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.particles.events import event_rng
from msdesign.physics import ATOMIC_MASS_KG as u, ELEMENTARY_CHARGE_C as e, Species, electron, ion
from msdesign.physics.collisions.rates import Channel, CrossSection, collision_partner, collision_rate
from msdesign.physics.collisions.scattering import scatter
from msdesign.physics.collisions.transport import (
    drift_diffusion, recoil_fraction, relaxation_energy_j, thermal_diffusion_m2_s)
from msdesign.physics.gas import Gas, cold_mean_free_path_m, first_event_probability, ideal_mixture
from msdesign.physics.kinematics import BOLTZMANN_J_K, kinetic_energy_j, thermal_sigma_m_s
from msdesign.tracing import trace_cascade, trace_field
from msdesign.tracing.boundaries import Wall
from msdesign.tracing.collisions import Collisions
from msdesign.tracing.snapshots import Snapshots
from msdesign.tracing.solvers.field import FieldUnavailable


N2 = Species("N2", 28*u, 0)
IP = ion(524, 1)
HP = Gas.ideal(N2, 1, 300)
HS = Channel("uncalibrated", IP, N2, "elastic", 2.27e-18)
BATH = Collisions(GasField.uniform((HP,)), (HS,), seed=0, sample_group="B4", record=True)
ZERO = (0., 0., 0.)
ROOT = ParticleRelease(IP, [1], [1.], [0.], [ZERO], [ZERO], cohort="root")


def test_ip_thermal_rate_conditional_partner_and_energy_frame():
    gas, he = ideal_mixture({N2: .8, Species("He", 4*u, 0): .2}, pressure_pa=1.25, temperature_k=300)
    assert gas == HP and he.ideal_pressure_pa == pytest.approx(.25)
    s = thermal_sigma_m_s(N2, 300)
    rate = collision_rate(HS, gas, ZERO)
    assert rate == pytest.approx(gas.density_m3*HS.area_m2*sqrt(8/pi)*s)
    assert rate == pytest.approx(261029.79436)
    assert collision_rate(HS, replace(gas, temperature_k=0), ZERO) == 0
    assert collision_rate(HS, replace(gas, velocity_m_s=(100, 0, 0)), (100, 0, 0)) == rate
    rng = np.random.default_rng(42)
    targets = np.array([collision_partner(HS, gas, ZERO, rng) for _ in range(2500)])
    assert np.mean(np.sum(targets**2, axis=1))/s**2 == pytest.approx(4., rel=.05)
    table = CrossSection((0., 2*e), (0., 4e-19), "target", "elastic", "linear-test-v1", IP, N2)
    with pytest.raises(ValueError, match="(?i)cross section source"):
        replace(table, process="total")
    c = replace(HS, area_m2=table)
    with pytest.raises(ValueError, match="species"):
        replace(c, projectile=ion(100, 1))
    with pytest.raises(ValueError, match="species"):
        replace(c, target=he.species)
    speed = sqrt(2*e/IP.mass_kg)
    assert c.area(speed)/1e-19 == pytest.approx(2)
    assert replace(c, area_m2=replace(table, frame="cm")).area(speed)/1e-19 == pytest.approx(2*28/552)
    with pytest.raises(ValueError, match="(?i)extrapolation"):
        collision_rate(c, gas, ZERO)
    formula = replace(HS, area_m2=lambda energy: HS.area_m2)
    for v in (ZERO, (0., 0., 2000.)):
        assert collision_rate(formula, gas, v) == pytest.approx(collision_rate(HS, gas, v), rel=1e-9)
        assert np.isfinite(collision_partner(formula, gas, v, rng)).all()
    with pytest.raises(ValueError, match="(?i)duplicate"):
        replace(BATH, channels=(HS, replace(HS, model="double-count")))
    with pytest.raises(ValueError, match="(?i)components"):
        trace_field(ROOT, collisions=replace(BATH, gas=GasField.uniform((gas, he))),
                    duration_s=1e-6, max_step_s=1e-6)


def test_isotropic_recoil_and_constant_rate_thermal_relaxation():
    length = cold_mean_free_path_m(HP.density_m3, HS.area_m2)
    assert first_event_probability(HP.density_m3, HS.area_m2, length) == pytest.approx(1-np.exp(-1))
    assert cold_mean_free_path_m(0, 1) is None
    equilibrium = 1.5*BOLTZMANN_J_K*300
    for mass in (28, 100, 524):
        particle = ion(mass, 1)
        fraction = recoil_fraction(particle, N2)
        assert fraction == pytest.approx(.5*(1-((mass-28)/(mass+28))**2))
        assert recoil_fraction(particle, N2, mean_cosine=1) == 0
        # Independently average the discrete collision recurrence over a Poisson count.
        amount = 0.
        probability = np.exp(-5.)
        energy = 3*equilibrium
        for i in range(50):
            amount += probability*energy
            energy += fraction*(equilibrium-energy)
            probability *= 5/(i+1)
        observed = relaxation_energy_j(particle, HP, initial_j=3*equilibrium, rate_s_inv=1e6, duration_s=5e-6)
        assert observed/equilibrium == pytest.approx(amount/equilibrium)


def test_gas_frame_drift_thermal_tensor_and_loss_bias():
    v = np.r_[np.eye(3), -np.eye(3)]
    source = ParticleRelease(IP, np.arange(6), np.ones(6), np.zeros(6), v, v+[2, 0, 0])
    stats = thermal_spread(IP, source.velocity_m_s, weights=source.weight, flow_m_s=(2, 0, 0))
    assert stats.drift_energy_j < np.finfo(float).eps**2 * stats.random_energy_j
    np.testing.assert_allclose(stats.temperature_tensor_k*BOLTZMANN_J_K/IP.mass_kg, np.eye(3)/3, atol=1e-15)
    t = np.array([0., 1., 3.])
    x = v*np.sqrt(6*t[:, None, None]*[1, 2, 2])+t[:, None, None]*[6, 0, 0]
    samples = Snapshots(source, t, source.particle_id, x)
    kwargs = dict(gas=replace(HP, velocity_m_s=(2, 0, 0)), axis=(1, 0, 0), reference_density_m3=2*HP.density_m3)
    assert drift(samples, field_v_m=2, **kwargs)[:5] == pytest.approx((4, 1, 2, 2, 1))
    assert drift(samples, field_v_m=0, **kwargs).mobility_m2_v_s is None
    x[1, 2] = np.nan
    with pytest.raises(ValueError, match="complete"):
        drift(replace(samples, position_m=x), field_v_m=2, **kwargs)
    change = cooling(source, [3, 2], source.velocity_m_s[[3, 2]], flow_m_s=ZERO)
    assert change.motion_j == 0 and change.selection_j < 0


@pytest.mark.parametrize("exit_radius", [None, .002])
def test_rf_gas_and_vacuum_have_separate_energy_contributions(exit_radius):
    source = replace(ROOT, position_m=[[.0007, 0, .01]], velocity_m_s=[[0, 0, 1000]])
    field = MultipoleField(4, .004, 0., .05, RFDrive(20., 1e6), exit_radius_m=exit_radius)
    for gas in (None, BATH):
        run = trace_field(source, field, collisions=gas, stop_s=4e-6, max_step_s=.1e-6,
                          sample_times_s={1: np.linspace(0, 4e-6, 401)})
        path, = run.tracks
        electric = [field.electric_v_m(x, t) for x, t in zip(path.position_m, path.time_s)]
        jumps = collision_work_j(run.collisions, run.observation.ends)[0] if gas else 0.
        balance = energy_balance(IP, initial_m_s=source.velocity_m_s[0], final_m_s=path.velocity_m_s[-1],
                                 positions_m=path.position_m, fields_v_m={"rf": electric},
                                 collisions_j=jumps, other_j=0.)
        assert abs(balance.residual_j)/e < 1e-4
        if gas:
            assert run.collisions.events and balance.collisions_j < 0


def test_competing_gases_share_one_depth_and_ignore_channel_order():
    he = Species("He", 4*u, 0)
    gases = (Gas(N2, 1e20, 0), Gas(he, 3e20, 0))
    src = replace(ROOT, velocity_m_s=[(1000, 0, 0)])
    channels = (HS, replace(HS, model="He", target=he))
    options = dict(duration_s=2e-6, max_step_s=2e-6)

    def simulate(gases, channels):
        conditions = replace(BATH, gas=GasField.uniform(gases), channels=channels)
        return trace_field(src, collisions=conditions, **options).collisions.events

    events = simulate(gases, channels)
    assert events == simulate(gases[::-1], channels[::-1])
    depth = event_rng(0, "root", 1, 1, "depth", sample_group="B4").exponential()
    assert events[0].time_s == pytest.approx(depth/(4e20*HS.area_m2*1000), abs=1e-18)


def test_pressure_interface_and_funnel_flow_match_the_installed_axis():
    low = Gas.ideal(N2, .2, 300, (0, 0, 500))
    split = AxialGas("z", (.0055,), (HP, low), "step")
    jet = AxialGas("x", (-.001, .001), (low, HP), "linear")
    assert split.at(.0055) == low
    translated = replace(split, knots_m=(13*.001,))
    x = 2*.001+11*.001
    assert x < translated.knots_m[0]
    assert translated.at(x) == translated.field().sample([0., 0., x], 0.).gases[0] == low
    assert translated.at(x-1.e-10) == HP
    assert jet.at(0.).velocity_m_s == (0., 0., 250.)
    for g, j in ((split, 2), (jet, 0)):
        field = g.field()
        for x in (-.01, 0., .0054, .0055, .006):
            assert field.sample(x*np.eye(3)[j], 0.).gases == (g.at(x),)
    with pytest.raises(ValueError, match="(?i)increasing"):
        replace(jet, knots_m=(0., 0.))
    with pytest.raises(ValueError, match="(?i)isothermal"):
        replace(split, states=(HP, replace(low, temperature_k=320)))
    with pytest.raises(ValueError, match="unit"):
        replace(jet, axis=(2., 0., 0.))
    assert replace(split, axis=(0., 0., 1.)) == split
    oblique = replace(jet, axis=(.6, -.8, 0.)).field()
    assert oblique.sample((.001, 0., 0.), 0.).gases[0].velocity_m_s[2] == pytest.approx(100.)


@pytest.mark.parametrize("normal", [(-1., 0., 0.), (.6, -.8, 0.)])
def test_directed_gas_plane_and_first_collision(normal):
    depth = event_rng(0, "root", 1, 1, "depth", sample_group="B4").exponential()
    dense = Gas(N2, depth/(.001*HS.area_m2), 0.)
    vacuum = Gas(N2, 0., 0.)
    profile = AxialGas(normal, (.002,), (vacuum, dense), "step")
    field = profile.field()
    n = np.array(normal)
    start = np.cross(n, (0., 0., .003))
    assert field.sample(start, 0.).vacuum
    assert field.sample(start+.002*n, 0.).gases == (dense,)
    source = replace(ROOT, position_m=[start], velocity_m_s=[1000*n])
    run = trace_field(source, collisions=replace(BATH, gas=field), duration_s=4e-6, max_step_s=4e-6)
    assert run.collisions.events[0].position_m == pytest.approx(start+.003*n, abs=1e-12)


def test_dual_cone_rz_and_rotated_xyz_do_not_fill_missing_or_exterior():
    axes = ([0., .001], [0., .003])
    data = np.broadcast_to([1e20, 300., 0., 500.], (2, 2, 1, 4)).copy()
    data[1, :, :, 2] = 100.
    rz = GasField.grid("cone", (N2,), axes, data)
    assert rz.sample([0., -.0005, .001], 0).gases[0].velocity_m_s == pytest.approx((0, -50, 500))
    assert rz.sample([.001, 0., .001], 0).gases[0].velocity_m_s == pytest.approx((100, 0, 500))
    assert rz.sample([0., .002, .001], 0).status == FieldStatus.OUTSIDE
    pose = Placement([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [.02, .01, 0])
    missing = np.concatenate((data, np.full_like(data[:1], np.nan)))
    rz = GasField.grid("jet", (N2,), ([0., .001, .002], axes[1]), missing, placement=pose)
    assert rz.sample(pose.position([0., .001, .001]), 0).status == FieldStatus.VALID
    assert rz.sample(pose.position([0., .001+1e-9, .001]), 0).status == FieldStatus.MISSING
    data = np.broadcast_to([1e20, 300., 20., 0., 0.], (2, 2, 2, 1, 5)).copy()
    data[-1, ..., 0] = np.nan
    flow = GasField.grid("pump", (N2,), (*axes, axes[0]), data, placement=pose)
    env = GasField.priority(flow, GasField.uniform(()))
    assert env.sample(pose.position(ZERO), 0).gases[0].velocity_m_s == (0, 20, 0)
    assert env.sample(pose.position([.0001, 0, 0]), 0).status == FieldStatus.MISSING
    assert env.sample(ZERO, 0).vacuum
    with pytest.raises(FieldUnavailable, match="missing"):
        trace_field(replace(ROOT, position_m=[pose.position([.0001, 0, 0])]),
                    collisions=replace(BATH, gas=env), duration_s=1e-6, max_step_s=1e-7)


@pytest.mark.parametrize("step", [9e-6, 1e-6])
def test_thin_gas_jet_between_integration_stages(step):
    depth = event_rng(0, "root", 1, 1, "depth", sample_group="B4").exponential()
    axis = [0., .00498, .00499, .005, .01]
    data = np.zeros((5, 2, 2, 1, 5))
    data[2, ..., 0] = 2*depth/(1e-5*HS.area_m2)
    jet = GasField.grid("jet", (N2,), (axis, [-1., 1.], [-1., 1.]), data)
    bath = replace(BATH, gas=jet, channels=(replace(HS, cosine=lambda energy, q: 1.),))
    run = trace_field(replace(ROOT, velocity_m_s=[(1000, 0, 0)]), max_step_s=step,
                      duration_s=9e-6, collisions=bath)
    assert run.collisions.events[0].position_m[0] == pytest.approx(axis[2], abs=1e-12)
    assert run.collisions.counts[1, HS.model, "jet"] == len(run.collisions.events)


def test_accumulated_opportunity_in_installed_ip_then_residual_bath_and_wall():
    # Choose the high pressure so that half the first depth is spent in HP, one quarter in LP.
    depth = event_rng(0, "root", 1, 1, "depth", sample_group="B4").exponential()
    hp = Gas(N2, .5*depth/(.001*HS.area_m2), 0)
    lp = replace(hp, density_m3=hp.density_m3/2)
    pose = Placement([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    ip = dual_pressure(edges_m=(.001, .002, .003), half_widths_m=(.002, .002), query_min_m=(0, -.01, -.01),
                       query_max_m=(.003, .01, .01), placement=pose, high=(hp,), low=(lp,))
    residual = replace(hp, density_m3=hp.density_m3/20)
    bath = replace(BATH, gas=GasField.priority(ip, GasField.uniform((residual,))),
                   channels=(replace(HS, cosine=lambda energy, q: 1.),))
    src = replace(ROOT, velocity_m_s=[[0, 0, 1000.]])
    wall = Wall(ObservationPlane.axial("collector", .014), "electrode", "absorb")
    options = dict(duration_s=20e-6, collisions=bath, max_step_s=20e-6)
    r = trace_field(src, boundaries=(wall,), **options)
    assert r.collisions.events[0].time_s == pytest.approx(13e-6, abs=1e-16)
    near = Wall(ObservationPlane.axial("grid", .0130001), "electrode", "absorb")
    with pytest.raises(ArithmeticError, match="(?i)order"):
        trace_field(src, boundaries=(near,), event_resolution_s=1e-9, **options)
    assert r.observation.ends[0].boundary.target == ("default", "collector")
    earlier = Wall(ObservationPlane.axial("grid", .012), "electrode", "absorb")
    assert not trace_field(src, boundaries=(earlier,), **options).collisions.events
    assert first_event_probability(1e10, 1e-21, .1) == pytest.approx(1e-12, abs=1e-23)


def test_rf_quench_time_dependent_gas_and_deterministic_restart():
    def read(p, t):
        return GasSample(FieldStatus.VALID, () if t < 1e-6 else (HP,))

    field = MultipoleField(2, .004, 0., .05, RFDrive(20., 1e6, stop_s=4e-6))
    bath = replace(BATH, gas=GasField((Region((), read),), breaks_s=(1e-6,)))
    big = 2**53+1
    source = ParticleRelease(IP, [1, big], [1., 3.], [0., 0.], [[1e-4, 0., .01]]*2, [ZERO]*2, cohort="root")
    opts = dict(max_step_s=.2e-6, collisions=bath)
    full = trace_field(source, field, stop_s=10e-6, **opts)
    early = trace_field(source, field, stop_s=4e-6, **opts)
    resumed = trace_field(source, field, resume=early, stop_s=10e-6, **opts)
    with pytest.raises(ValueError, match="(?i)continuation"):
        trace_field(source, resume=early, stop_s=10e-6, **opts)
    with pytest.raises(ValueError, match="(?i)pending"):
        trace_field(source, field, stop_s=10e-6,
                    resume=replace(early, collisions=replace(early.collisions, pending={})), **opts)
    for j in (1, 0):
        pid = int(source.particle_id[j])
        single = replace(ROOT, particle_id=[pid], position_m=source.position_m[j:j+1])
        part = trace_field(single, field, max_step_s=.125e-6, collisions=bath,
                           sample_times_s={pid: [2e-6, 6e-6]}, stop_s=10e-6)
        expected = [event for event in full.collisions.events if event.particle_id == pid]
        assert all(event.time_s >= 1e-6 for event in expected)
        for batch in (part.collisions.events, early.collisions.events+resumed.collisions.events):
            subset = [event for event in batch if event.particle_id == pid]
            assert [x.number for x in subset] == [x.number for x in expected]
            np.testing.assert_allclose([x.time_s for x in subset], [x.time_s for x in expected], atol=1e-15)
        assert resumed.observation.ends[j].last.velocity_m_s == pytest.approx(
            full.observation.ends[j].last.velocity_m_s, abs=1e-7)
    assert full.collisions.events
    summary = trace_field(source, field, stop_s=10e-6, max_step_s=.2e-6, collisions=replace(bath, record=False))
    assert summary.collisions.events is None and summary.collisions.counts == full.collisions.counts
    assert summary.observation.ends == full.observation.ends
    with pytest.raises(ValueError, match="complete"):
        collision_work_j(summary.collisions, summary.observation.ends)
    free = trace_field(source, stop_s=10e-6, **opts)
    end = [track.last.velocity_m_s for track in free.observation.ends]
    np.testing.assert_allclose(collision_work_j(free.collisions, free.observation.ends),
                               kinetic_energy_j(IP, end), rtol=1e-12)
    selected = trace_field(source, field, stop_s=10e-6, max_step_s=.2e-6,
                           collisions=replace(bath, record=frozenset({big})))
    assert selected.collisions.events == tuple(e for e in full.collisions.events if e.particle_id == big)


def test_split_flight_requires_disjoint_complete_prescribed_motion():
    from msdesign.compute.population import independent_births, new_ranges, ordered_native_tracks, trace_population
    from msdesign.tracing.motion import MotionOrigin
    from msdesign.execution.local import Local
    from msdesign.physics.emission import langmuir_fry
    from msdesign.tracing import Prescribed

    source = ParticleRelease(IP, [9, 2], [1., 3.], [0., 0.], [ZERO]*2,
                             [[0., 0., 500.], [0., 0., -500.]], cohort="test")
    with pytest.raises(TypeError, match="prescribed"):
        trace_population(source, langmuir_fry, batch_size=1)
    assert list(new_ranges(source, 5, assigned=[(1, 2)])) == [(0, (0, 1))]
    with pytest.raises(ValueError, match="Overlapping"):
        next(new_ranges(source, 1, assigned=[(1, 2), (1, 2)]))
    plane = ObservationPlane.axial("gate", .0002)
    wall = Wall(ObservationPlane.axial("collector", .0004), "electrode", "absorb")
    problem = Prescribed(lambda: dict(collisions=BATH, max_step_s=1e-7, duration_s=1e-6, retain_dense=True,
                                      planes=[plane], boundaries=[wall]))
    times = {9: [1e-7], 2: [3e-7]}
    whole = trace_population(source, problem, sample_times_s=times)
    rows = [(i, str(i), [replace(whole.tracks[i], origin=MotionOrigin(batch, str(i)))])
            for i, batch in independent_births(source, 1)]
    joined = ordered_native_tracks(source, reversed(rows))
    assert [(t.particle_id, t.origin.trial) for t in joined] == [(9, "0"), (2, "1")]
    for wrong in (rows[:1], rows+rows, [(0, "other", rows[0][2]), rows[1]]):
        with pytest.raises(ValueError):
            ordered_native_tracks(source, wrong)
    with Local() as local:
        parts = trace_population(source, problem, batch_size=lambda remaining: 1,
                                 sample_times_s=times, dispatch=local.run)
        assert parts.observation.ends == whole.observation.ends and parts.contacts == whole.contacts
        assert whole.contacts and parts.observation.particle_id.tolist() == [9]
        assert parts.collisions.events == whole.collisions.events
        assert parts.tracks[1].state_at(3e-7) == whole.tracks[1].state_at(3e-7)
        for result in (whole, parts):
            result.source.require_same_births(source)
        np.testing.assert_array_equal(whole.snapshots_at([1e-7]).position_m, parts.snapshots_at([1e-7]).position_m)

        def corrupt(method, jobs, **options):
            first, second = local.run(method, jobs, **options)
            yield first
            if duplicate:
                yield first
        for duplicate in (True, False):
            with pytest.raises(ValueError, match="overlapping|Incomplete"):
                trace_population(source, problem, dispatch=corrupt, batch_size=1)


def test_control_replay_checks_collisions_before_quench_only():
    from msdesign.compute.replay import ReplayBasis, ReplayPass, replay
    from msdesign.fields.timing import Action, Control, Trigger
    from msdesign.tracing.motion import PrefixCheck

    start = replace(ROOT, position_m=[[.0002, 0, .01]])
    basis = ReplayBasis("rf0", "thermal", "bore", BATH.random_stream)
    when = 10e-6
    quench = Control(Trigger("retrospective", when, 14e-6), (Action(("rf", "drive"), when, when),))
    check = PrefixCheck(start, [(1, 5e-6)], 1e-12, 1e-6, 1e-15)

    def simulate(src, *, controls):
        drive = RFDrive(20., 1e6, stop_s=when if controls else None)
        rf = MultipoleField(2, .004, 0., .05, drive)
        run = trace_field(src, rf, collisions=BATH, stop_s=14e-6, max_step_s=.1e-6, sample_times_s={1: [5e-6]})
        return ReplayPass(src, basis, controls, [(1, run.tracks[0].state_at(5e-6))],
                          observation=run.observation, collisions=run.collisions)

    first = simulate(start, controls=())
    second = replay(simulate, first, quench, basis=basis, check=check)
    assert first.observation.ends != second.observation.ends
    with pytest.raises(ValueError, match="(?i)missing"):
        replace(first, collisions=None)
    event, *rest = first.collisions.events
    assert event.time_s < when
    with pytest.raises(ValueError, match="(?i)collision count"):
        replace(first, collisions=replace(first.collisions, counts={(2, event.model, event.zone): len(rest)+1}))
    with pytest.raises(ValueError, match="(?i)index"):
        replace(first, collisions=replace(first.collisions, events=(replace(event, number=2), *rest)))
    wrong = replace(first.collisions, events=(replace(event, target_m_s=ZERO), *rest))
    with pytest.raises(ValueError, match="(?i)collision history"):
        replay(lambda *a, **k: second, replace(first, collisions=wrong), quench, basis=basis, check=check)


@pytest.mark.parametrize("process", ["elastic", "excitation", "ionization"])
def test_scatter_conserves_momentum_and_energy_in_moving_gas(process):
    channel = Channel("illustration", electron(), N2, process, 2e-20,
                      0 if process == "elastic" else 10*e,
                      primary_fraction=.4 if process == "ionization" else None)
    a, b = np.array([3e6, 1e6, -1e5]), np.array([100., 200., -10.])
    result = scatter(channel, a, b, np.random.default_rng(42))
    products = [(electron(), result.primary_m_s), *result.products]
    if result.neutral_m_s is not None:
        products.append((N2, result.neutral_m_s))
    total = sum(s.mass_kg*np.asarray(v) for s, v in products)
    np.testing.assert_allclose(total, a*electron().mass_kg+b*N2.mass_kg, rtol=2e-13)
    initial = .5*(electron().mass_kg*(a@a)+N2.mass_kg*(b@b))
    assert sum(.5*s.mass_kg*np.dot(v, v) for s, v in products)/e == pytest.approx((initial-channel.threshold_j)/e)
    assert sum(s.charge_c for s, _ in products) == -e
    if process != "elastic":
        assert channel.area(1.) == 0


def _ei_conditions(cap=12):
    tube = AperturedTube()
    positive = Species("N2+", N2.mass_kg-electron().mass_kg, e)
    channels = (Channel("ionize", electron(), N2, "ionization", 2e-20, 10*e, primary_fraction=.5),
                Channel("prescribed-free-ion", positive, N2, "elastic", 0.))
    env = GasField.priority(tube.gas_field(Gas(N2, 1e25, 0)), GasField.uniform(()))
    return dict(collisions=replace(BATH, gas=env, channels=channels, record=True),
                max_step_s=1e-10, stop_s=2e-10, max_products=cap)


def test_exchange_retires_parent_and_ei_cascade_keeps_direct_links():
    c = Channel("equal-mass", ion(28, 1), N2, "exchange", 1e-18)
    source = replace(ROOT, species=c.projectile, velocity_m_s=[(1000, 0, 0)])
    bath = replace(BATH, gas=GasField.uniform((Gas(N2, 1e23, 0),)), channels=(c,))
    first, second = trace_cascade(source, stop_s=1e-6, max_step_s=1e-6, collisions=bath, max_products=1)
    assert first.observation.ends[0].reason == "reaction"
    assert second.observation.ends[0].last.velocity_m_s == ZERO
    assert second.observation.source.cohort != source.cohort
    beam = VolumeSource(.001, .001, .0005, sqrt(2*38*e/electron().mass_kg))
    src = beam.release([2**53+1, 3], seed=2, sample_group="EI", cohort="primary")
    positive = Species("N2+", N2.mass_kg-electron().mass_kg, e)
    from msdesign.compute.population import trace_population
    from msdesign.tracing import Prescribed
    from msdesign.execution.local import Local
    from msdesign.execution.resources import Resources
    with pytest.raises(OverflowError):
        trace_cascade(src, **_ei_conditions(1))
    traces = trace_cascade(src, **_ei_conditions())
    with Local(workers=2, probe=True, each=Resources(1, 256 << 20, 256 << 20),
               available=lambda: Resources(2, 2**30, 2**30)) as local:
        split = trace_population(src, Prescribed(_ei_conditions, cascade=True), dispatch=local.run, batch_size=1)
    for a, b in zip(traces, split, strict=True):
        a.source.require_same_births(b.source)
        assert a.observation.ends == b.observation.ends
        assert a.collisions.production == b.collisions.production
        assert a.collisions.events == b.collisions.events
        assert a.collisions.counts == b.collisions.counts
        assert a.collisions.pending == b.collisions.pending
    with Local() as local, pytest.raises(OverflowError):
        trace_population(src, Prescribed(lambda: _ei_conditions(11), cascade=True), dispatch=local.run, batch_size=1)
    births = [event for r in traces for event in r.collisions.production]
    assert len(births) == 6 and sum(e.parents[0][0] != "primary" for e in births) == 2
    assert sum(len(r.observation.source.particle_id) for r in traces) == 14
    from msdesign.analysis.beam.population import product_totals
    groups = [r.observation.source for r in traces[1:]]
    target = {g.cohort: g.particle_id for g in groups if g.species == positive}
    totals = product_totals(src, groups, reversed(births), selected=target)
    assert totals.population.count == 2 and totals.events.count == 6 and totals.event_yield == 3
    with pytest.raises(ValueError, match="(?i)Missing|Unknown"):
        product_totals(src, groups, births[:-1], selected=target)


def test_homogeneous_damping_and_thermal_diffusion_without_discrete_events():
    drag = 1e5
    D = thermal_diffusion_m2_s(IP, 300, drag)
    options = dict(flow_m_s=(3, 0, 0), drag_s_inv=drag, duration_s=20/drag)
    x, v = drift_diffusion(ZERO, (2e5, 0, 0), diffusion_m2_s=0, **options)
    assert v[0] == pytest.approx(5.)
    assert x[0] == pytest.approx(5*19/drag)
    # Symmetric cubature has exactly the required 6D normal first and second moments.
    z = np.vstack((np.eye(6), -np.eye(6))).reshape(12, 2, 3)*sqrt(6)
    x, v = np.moveaxis([drift_diffusion(ZERO, ZERO, diffusion_m2_s=D, normal=row, **options)
                        for row in z], 1, 0)
    assert np.var(v[:, 1:]) == pytest.approx(thermal_sigma_m_s(IP, 300)**2, rel=1e-12)
    assert np.var(x[:, 1:]) == pytest.approx(2*D*(20-1.5)/drag, rel=1e-9)
    assert np.mean(x[:, 1:]*v[:, 1:]) == pytest.approx(D*(1-np.exp(-20))**2, rel=1e-12)
