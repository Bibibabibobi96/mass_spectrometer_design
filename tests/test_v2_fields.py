from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from msdesign import particles, physics, tracing
from msdesign.analysis.beam import transmission
from msdesign.components.rf_multipole import CircularQuadrupole, IdealQuadrupole
from msdesign.fields.drive import DriveTable, PulseDrive, RFDrive, StaticDrive, SumDrive
from msdesign.fields.electric import FieldSample, FieldStatus, UniformField
from msdesign.fields.response import GridDomain, ResponseBasis
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.tracing.terminal import Loss, StopReason


def test_static_response_fixed_once_and_domains():
    from msdesign.geometry.electrodes import Body
    from msdesign.geometry.solids import Box

    # A and B have the same local name. Opposite unit slopes across a 1 mm gap.
    left, right = ("a", "plate"), ("b", "plate")
    axes = tuple(np.array([0., .001]) for _ in range(3))
    fixed = np.zeros((2, 2, 2, 3))
    fixed[..., 2] = 5000
    unit = {left: fixed/5, right: -fixed/5}
    gap = GridDomain("gap", axes, fixed, unit)
    mask = Body("wall", Box(.0005, .002, .001))
    guard = GridDomain("guard", (axes[0]/2, *axes[1:]), fixed*0,
                       {right: fixed*0, left: fixed*0}, solids=(mask,))
    basis = ResponseBasis((guard, gap))
    point = [.00075, .0005, .0005]
    settings = {right: 5., left: 12.}
    a = basis.at_voltages(settings)
    settings[left] = 0.
    b = basis.at_voltages({left: 1., right: 4.})
    for field, difference_v in ((a, 12.), (b, 2.), (a, 12.)):
        sample = field.sample(point, 0.)
        assert sample.status is FieldStatus.VALID and sample.magnetic_t is None
        assert sample.electric_v_m == pytest.approx([0., 0., difference_v/.001], abs=1e-10)
    assert a.sample([.0005]*3, 0.).electric_v_m.tolist() == [0, 0, 0]
    assert a.sample([0., .0005, .0005], 0.).status is FieldStatus.SOLID
    assert a.sample([.002, .0005, .0005], 0.).status is FieldStatus.OUTSIDE
    alternate = replace(gap, fixed_v_m=fixed*2)
    assert replace(a, basis=ResponseBasis((alternate,))).sample(point, 0.).electric_v_m[2] == pytest.approx(17000.)
    for wrong in ({left: True, right: 5}, {left: 1}, {left: 1, ("c", "plate"): 5}, [1, 5]):
        with pytest.raises(ValueError):
            basis.at_voltages(wrong)
    with pytest.raises(ValueError):
        ResponseBasis((gap, replace(guard, per_volt={right: fixed})))
    with pytest.raises(ValueError):
        replace(gap, solids=(lambda p: True,))
    fixed[0, 0, 0] = np.nan
    assert a.sample(point, 0.).electric_v_m[2] == pytest.approx(12000.)
    assert a.basis is b.basis is basis
    for order in ((left, right), (right, left)):
        cancelled = basis.at_voltages(dict.fromkeys(order, 1e16))
        assert cancelled.sample(point, 0.).electric_v_m[2] == 5000.
    for data in (gap.axes_m[0], gap.per_volt[left], gap.fixed_v_m, sample.electric_v_m):
        with pytest.raises(ValueError):
            data.setflags(write=True)
    missing = replace(gap, name="missing", fixed_v_m=fixed)
    overlay = ResponseBasis((missing, gap)).at_voltages({left: 0, right: 0})
    assert overlay.sample(point, 0.).status is FieldStatus.MISSING
    assert overlay.sample([.001]*3, 0.).status is FieldStatus.VALID
    unit[left][0, 0, 0] = np.nan
    partial = ResponseBasis((replace(gap, per_volt=unit),))
    assert partial.at_voltages({left: 0, right: 1}).sample(point, 0.).status is FieldStatus.VALID
    assert partial.at_voltages({left: 1, right: 0}).sample(point, 0.).status is FieldStatus.MISSING


def test_installed_dynamic_fields_and_clock_edges():
    axes = ([0., 1., 3.], [0., 2.], [0., 4.])
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    pose = Placement([[0,-1,0],[1,0,0],[0,0,1]], [10, 4, 8])
    a, b = ("first", "x"), ("next", "x")
    basis = ResponseBasis((GridDomain("rotated", axes, xyz, {a: xyz, b: -xyz}, placement=pose),))
    rf = RFDrive(2, 1, stop_s=.5)
    table = DriveTable({a: SumDrive((rf, StaticDrive(1))), b: PulseDrive(4, .25, .75)})
    active = basis.driven_by(table)
    candidate = basis.driven_by(table.updated({b: StaticDrive(0)}))
    assert active.breaks_s == (.25, .5, .75)
    point = pose.position((2., 1., 2.))
    for field, t, scale in ((active, .25, 0), (candidate, .25, 4), (active, .5, -2), (active, .75, 2)):
        sample = field.sample(point, t)
        assert sample.electric_v_m == pytest.approx(scale*np.array([-1., 2., 2.]))
    with pytest.raises(TypeError):
        table.channels[a] = StaticDrive(1)
    with pytest.raises(ValueError):
        table.updated({("other", "x"): StaticDrive(1)})
    with pytest.raises(ValueError):
        active.sample(point, np.inf)
    with pytest.raises(ValueError):
        FieldSample(FieldStatus.SOLID, (0,0,0))
    magnet = UniformField(FieldSample(FieldStatus.VALID, magnetic_t=(0,0,1)))
    assert magnet.sample(point, .25).electric_v_m is None


def test_drive_uses_the_represented_time_before_comparison_or_phase():
    t = np.array([2e-6, 12e-6, .10000003], dtype=np.float32)
    pulse = PulseDrive(np.float32(100), 2e-6, 12e-6)
    assert float(t[0]) < pulse.start_s and pulse.voltage_v(t)[0] == 0.
    for drive in (pulse, RFDrive(np.float32(70), np.float32(1.1e6)), StaticDrive(12)):
        assert drive.voltage_v(t).dtype == np.float64
        np.testing.assert_array_equal(drive.voltage_v(t), drive.voltage_v(t.astype(np.float64)))
        for bad in ([True, 1], np.nan, np.inf):
            with pytest.raises(ValueError):
                drive.voltage_v(bad)
    with pytest.raises(ValueError):
        StaticDrive(False)


def test_scan_conditions_and_empty_drive_iterator(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from msdesign.compute import flight
    from msdesign.adapters.simion.geometry import native_gem, plate_gem
    from msdesign.geometry.layout import Instance, Layout
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import TrackEnd
    from research.rf_drive_scan import run as rf
    from research.static_response import run as dc

    assert rf.run_case(None, None, executable=None, drives=iter(())) == dict(source=None, field=None, results=[])
    placed = Instance("rf", Placement(translation_m=(.015, .015, 0.)), electrodes=rf.RODS.electrodes)
    rods = Layout("rods", (placed,))
    gem, groups = native_gem(rods.electrode_geometry, surface="none", pitch_m=.00025, extent_m=(.03, .03, .011))
    assert groups == {("rf", "x"): 1, ("rf", "y"): 2}
    assert gem.count("e(1)") == gem.count("e(2)") == 2
    assert "cylinder3d(23.592,15,1,23.592,15,9,4.592)" in gem
    with pytest.raises(ValueError, match="计算区域"):
        native_gem(rods.electrode_geometry, surface="none", pitch_m=.00025, extent_m=(.02, .02, .011))
    assert "box3d(0,0,10,4,4,11)" in plate_gem(pitch_m=.00025, width_m=.004, gap_m=.01, backing_m=.001)[0]

    # Use real request keys. Stop before staging files or launching a solver.
    def native(op, *, fresh=False, **kwargs):
        return tmp_path / op.key / ("fresh" if fresh else "original")

    run = SimpleNamespace(inputs=SimpleNamespace(identify=lambda _: "fixture"), submit=native)
    monkeypatch.setattr("msdesign.adapters.simion.requests.native_inputs", lambda *a, **kw: {"seed": "fixture"})
    def recorded(work, source, planes, **kwargs):
        ends = tuple(TrackEnd(pid, StopReason.DOMAIN_EXIT, complete=True) for pid in source.particle_id)
        rows = [(source.particle_id[0], k*1e-5, planes[0].center_m, planes[0].normal, 0, 1, k)
                for k in (1, 2)]
        return Observation.from_crossings(source, planes, rows, ends, method=str(work))

    monkeypatch.setattr(flight, "extract", recorded)
    seed = tmp_path / "seed.iob"
    drives = (RFDrive(70., 1.1e6, waveform=w) for w in ("sine", "cosine", "sine"))
    with pytest.raises(ValueError, match="连续射频"):
        rf.run_case(None, None, executable=None, drives=[RFDrive(7, 1), RFDrive(7, 1, stop_s=1)])
    with pytest.raises(ValueError):
        dc.run_case(None, None, executable=None, voltages_v=[True])
    with pytest.raises(ValueError, match="唯一"):
        dc.run_case(None, None, executable=None, planes=(dc.PLANES[0],)*2)
    with pytest.raises(ValueError):
        dc.run_case(None, None, executable=None, max_step_s=True)
    a, b, again = rf.run_case(run, seed, executable=tmp_path/"offline.exe", drives=drives)["results"]
    assert a is not again and a["observation"] is again["observation"]
    assert (a["waveform"], b["waveform"]) == ("sine", "cosine")
    assert a["work"] != b["work"]
    assert a["population"] == (2, 4.) and a["arrivals"] == (1, 1.)
    assert a["transmission"] == b["transmission"] == .25

    scan = dc.run_case(run, seed, executable=tmp_path/"offline.exe", voltages_v=iter((30., 60., 30.)), planes=iter(dc.PLANES), fresh_a=True)
    assert scan["observations"][0] is scan["observations"][2]
    assert all(obs.planes == dc.PLANES for obs in scan["observations"])
    assert scan["voltages_v"] == (30., 60., 30., 30.)
    assert scan["work"] == [obs.method for obs in scan["observations"]]
    first, second, reused, independent = scan["work"]
    assert first == reused and len({first, second, independent}) == 3


def test_native_response_uses_named_channels_and_canonical_volts(tmp_path):
    from msdesign.adapters.simion import preparation_key
    from msdesign.adapters.simion.geometry import plate_gem

    gem = plate_gem(pitch_m=.00025, width_m=.004, gap_m=.01, backing_m=.001)
    a, b = ("plates", "lower"), ("plates", "upper")

    def key(values):
        return preparation_key(tmp_path/"offline.exe", gem, values, 1e-7, identify=lambda _: "fixture")

    assert key({a: 70, b: 0}) == key({b: 0., a: 70.}) != key({a: 70., b: 1.})
    for bad in ({a: False, b: 0}, {a: np.inf, b: 0}, {a: 70}, {a: 70, ("other", "upper"): 0}):
        with pytest.raises(ValueError):
            key(bad)


def test_rf_probe_translation_checks_coordinates_units_and_interpolation(tmp_path):
    from itertools import product
    from research.rf_drive_scan.run import _sampled_field

    xy = np.array([0., .001])
    z = np.array([0., .002])
    path = tmp_path / "field_samples.csv"
    header = "x_mm,y_mm,z_mm,potential_v,ex_v_mm,ey_v_mm,ez_v_mm\n"
    lines = [f"{x},{y},{h},0,{x},{-y},0\n" for x,y,h in product((0,1), (0,1), (0,2))]
    path.write_text(header + "".join(lines))
    drive = RFDrive(70., 1e6)
    field = _sampled_field(tmp_path, xy, z, drive)
    sample = field.sample([.0005, .00025, .001], .25e-6)
    assert sample.electric_v_m == pytest.approx((35000., -17500., 0.))
    path.write_text(header + "".join(reversed(lines)))
    with pytest.raises(ValueError, match="坐标顺序"):
        _sampled_field(tmp_path, xy, z, drive)


def test_missed_observation_aperture_is_not_a_physical_loss():
    from msdesign.analysis.beam import final_transmission
    from msdesign.particles import ParticleRelease

    source = ParticleRelease(physics.ion(100, 1), [1], [1.], [0.], [[.002,0,.001]], [[0,0,1000.]])
    field = IdealQuadrupole(.004, 0., .01).driven_by(RFDrive(0., 1e6))
    plane = ObservationPlane.axial("monitor", .006, radius_m=.001)
    trace = tracing.trace_field(source, field, planes=(plane,), stop_on=(plane.key, 1),
                                max_step_s=field.drive.period_s/32, duration_s=10e-6)
    obs = trace.observation.select(plane=plane, direction=1)
    assert transmission(source, obs) == 0.
    assert obs.ends[0].reason is StopReason.DOMAIN_EXIT and obs.ends[0].loss is None
    assert obs.ends[0].stop_s == pytest.approx(9e-6)
    assert obs.ends[0].boundary.target == ("multipole", "z+")
    with pytest.raises(ValueError, match="结局未知"):
        final_transmission(source, obs)


def test_pulsed_sampled_motion_uses_absolute_edges_not_output_spacing():
    axis = [-.02, .02]
    zero = np.zeros((2, 2, 2, 3))
    key = ("foreign", "pulse")
    domain = GridDomain("bore", (axis,)*3, zero, {key: zero+[0., 0., 1.]})
    field = ResponseBasis((domain,)).driven_by(DriveTable({key: PulseDrive(100., 2e-6, 4e-6)}))
    big = 2**53+1
    src = particles.ParticleRelease(physics.ion(100, 1), [big, 3], [1., 1.], [1e-6, 3e-6],
                                    [[0.,0.,0.]]*2, [[0.,0.,0.]]*2)
    options = dict(max_step_s=9e-6, stop_s=6e-6)
    sample = {3: [4e-6, 5e-6], big: [2e-6, 3e-6, 4e-6]}
    flight = tracing.trace_field(src, field, sample_times_s=sample, **options)
    first, second = flight.tracks
    assert first.particle_id == big and first.time_s[0] == 1e-6
    a = 100.*src.species.charge_to_mass_c_kg
    np.testing.assert_allclose(first.velocity_m_s[:,2], a*1e-6*np.array([0,0,1,2,2]), atol=1e-10, rtol=0)
    np.testing.assert_allclose(second.velocity_m_s[:,2], a*1e-6*np.array([0,1,1,1]), atol=1e-10, rtol=0)
    assert first.position_m[-1,2] == pytest.approx(6e-12*a, abs=1e-15)
    assert flight.observation.ends == tracing.trace_field(src, field, **options).observation.ends
    assert not flight.observation.planes
    with pytest.raises(ValueError, match="母群"):
        tracing.trace_field(src, field, sample_times_s={3: []}, **options)
    missing = replace(domain, fixed_v_m=zero+np.nan)
    with pytest.raises(ValueError, match="missing"):
        tracing.trace_field(src, ResponseBasis((missing,)).at_voltages({key: 0}), **options)


def test_magnetic_rotation_crosses_oriented_plane_again_with_original_id():
    field = UniformField(FieldSample(FieldStatus.VALID, [0., 0., 0.], [0., 0., 1.]))
    plane = ObservationPlane("side", (0., 0., 0.), "sector", normal=(1., 0., 0.))
    src = particles.ParticleRelease(physics.ion(100, 1), [91], [1.], [3e-6],
                                    [[0.,0.,0.]], [[1000.,0.,0.]])
    omega = src.species.charge_to_mass_c_kg
    period = 2*pi/omega
    options = dict(max_step_s=period/24, planes=(plane,), stop_on=(plane, -1, 2), duration_s=2*period)
    with pytest.raises(ValueError, match="磁场"):
        tracing.trace_field(src, field, **options)
    with pytest.raises(ValueError, match="零电场"):
        tracing.trace_field(src, UniformField(FieldSample(FieldStatus.VALID, magnetic_t=[0.,0.,1.])),
                            magnetic=True, **options)
    result = tracing.trace_field(src, field, magnetic=True, **options)
    obs = result.observation
    assert obs.direction.tolist() == [-1, 1, -1]
    assert obs.crossing.tolist() == [1, 1, 2]
    assert obs.end_for(91).stop_s == pytest.approx(3e-6+1.5*period, abs=1e-15)
    assert obs.position_m[-1,1] == pytest.approx(-2000./omega, abs=1e-12)
    assert obs.velocity_m_s[-1] == pytest.approx([-1000., 0., 0.], abs=1e-7)


def test_electric_drive_and_same_basis():
    zero = 0.09e-6
    drive = RFDrive(70.0, 1.1e6, time_zero_s=zero)
    expected_times = zero + np.arange(4) / (4 * 1.1e6)
    assert drive.voltage_v(expected_times) == pytest.approx([0, 70, 0, -70], abs=1e-11)
    assert RFDrive(70.0, 1.1e6, time_zero_s=zero, waveform="cosine").voltage_v(zero) == 70
    assert drive.with_amplitude_v(100.0).voltage_v(expected_times[1]) == pytest.approx(100)
    assert StaticDrive(-5).voltage_v(expected_times).tolist() == [-5] * 4
    assert PulseDrive(4.0, 1.0, 2.0, -1.0).voltage_v([0, 1, 2]).tolist() == [-1, 3, -1]

    axes = tuple(np.array([-1.0, 1.0]) for _ in range(3))
    fixed = np.ones((2, 2, 2, 3))
    unit = np.zeros_like(fixed)
    mode = ("rf", "balanced")
    unit[..., 0] = 2
    basis = ResponseBasis((GridDomain("mode", axes, fixed, {mode: unit}),))
    for amplitude in (70.0, 100.0):
        sampled = basis.driven_by(DriveTable({mode: drive.with_amplitude_v(amplitude)}))
        result = sampled.sample([0, 0, 0], expected_times[1])
        assert result.electric_v_m == pytest.approx([1 + 2 * amplitude, 1, 1])


@pytest.mark.parametrize("amplitude,phase", [(70., 0.), (70., pi / 2), (100., 0.)])
def test_ideal_rf_with_independent_rk45(amplitude, phase):
    # 短代表题沿用旧官方四极的半径、频率、物种和 2 eV 名义能量。
    # 用解析势与独立 RK45 二阶方程对照，圆杆电极仅使用独立的几何输入。
    radius, frequency, clock_zero = .004, 1.1e6, .07e-6
    geometry = IdealQuadrupole(radius, 0, .008)
    circular = CircularQuadrupole(radius, radius * 1.148, 0, .008)
    assert circular.rod_centers_xy_m[2][1] - circular.rod_radius_m == pytest.approx(radius)
    wave = RFDrive(amplitude, frequency, phase, clock_zero)
    field = geometry.driven_by(wave)
    table = circular.group_drives("quad", wave, common_v=3., differential_v=2.)
    t = clock_zero + (.5*pi-phase)/(2*pi*frequency)
    assert table.voltages_v(t) == pytest.approx({("quad", "x"): 5+amplitude, ("quad", "y"): 1-amplitude})
    assert field.sample([radius, 0, .002], t).status is FieldStatus.OUTSIDE
    mass, q = 100 * 1.66053906660e-27, 1.602176634e-19
    vz = sqrt(2 * 2.0 * q / mass)
    birth = [.29e-6, .64e-6]
    coordinates = [[.035e-3, -.012e-3, .0001], [radius * .99, 0, .0001]]
    velocities = [[1, -3, vz], [2000, 0, vz]]
    release = particles.ParticleRelease(
        species=physics.ion(100, 1), time_s=birth, particle_id=[17, 41], weight=[2, 1],
        position_m=coordinates, velocity_m_s=velocities,
    )
    plane = ObservationPlane.axial("exit", .0079, instance="ideal-rf", radius_m=.0036)
    point = np.array([.00031, -.00016, .002])
    time = .16e-6

    def quadratic_potential(position, absolute_time):
        wave = np.sin(2 * pi * frequency * (absolute_time - clock_zero) + phase)
        return amplitude * wave * ((position[0] / radius)**2 - (position[1] / radius)**2)

    delta = 1e-7
    expected_field = [
        -(quadratic_potential(point + vector, time) - quadratic_potential(point - vector, time))
        / (2 * delta)
        for vector in np.eye(3) * delta
    ]
    assert field.potential_v(point, time) == pytest.approx(quadratic_potential(point, time), abs=1e-12)
    assert field.electric_v_m(point, time) == pytest.approx(expected_field, abs=1e-7)
    outlet_time = birth[0] + (plane.z_m - coordinates[0][2]) / vz

    def derivative(absolute_time, state):
        x, vx, y, vy = state
        rate = 2 * q / mass / radius**2 * amplitude * np.sin(
            2 * pi * frequency * (absolute_time - clock_zero) + phase
        )
        return [vx, -rate * x, vy, rate * y]

    x, y, _ = coordinates[0]
    vx, vy, _ = velocities[0]
    reference = solve_ivp(derivative, (birth[0], outlet_time), [x, vx, y, vy],
                          method="RK45", max_step=1 / (128 * frequency), rtol=2e-12,
                          atol=[1e-16, 1e-10, 1e-16, 1e-10])
    assert reference.success
    ref_x, ref_vx, ref_y, ref_vy = reference.y[:, -1]
    def integrate(steps):
        flight = tracing.trace_field(release, field, planes=(plane,), stop_on=(plane.key, 1),
                                     duration_s=8e-6, max_step_s=wave.period_s/steps, aperture_loss=True)
        assert flight.tracks is None
        return flight.observation.select(plane=plane, direction=1)

    obs, fine = integrate(32), integrate(64)
    assert obs.particle_id.tolist() == [17]
    assert obs.direction.tolist() == [1]
    assert obs.plane_index.tolist() == [0]
    assert transmission(release, obs) == pytest.approx(2 / 3)
    assert obs.ends[0].reason is StopReason.PLANE and obs.ends[0].loss is None
    assert obs.ends[1].reason is StopReason.APERTURE and obs.ends[1].loss is Loss.APERTURE
    assert obs.time_s[0] == pytest.approx(outlet_time, abs=1e-12)
    assert obs.position_m[0] == pytest.approx([ref_x, ref_y, plane.z_m], abs=5e-10)
    assert obs.velocity_m_s[0] == pytest.approx([ref_vx, ref_vy, vz], abs=5e-4)
    assert obs.position_m == pytest.approx(fine.position_m, abs=5e-10)
    assert obs.velocity_m_s == pytest.approx(fine.velocity_m_s, abs=5e-4)

