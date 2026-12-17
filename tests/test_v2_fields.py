from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from msdesign import particles, physics, tracing
from msdesign.analysis.beam import transmission
from msdesign.components.rf_multipole import CircularQuadrupole, IdealQuadrupole
from msdesign.fields.drive import PulseDrive, RFDrive, StaticDrive
from msdesign.fields.response import FieldStatus, GridDomain, ResponseBasis
from msdesign.geometry.shapes import ObservationPlane
from msdesign.tracing.terminal import TerminalReason


def test_static_response_fixed_once_and_domains():
    # 1-D Laplace: boundaries 1 mm apart; fixed slope 5 V over the gap.
    # Unit channel changes the left boundary by 1 V or the right boundary by 1 V.
    axes = tuple(np.array([0.0, 0.001]) for _ in range(3))
    fixed = np.zeros((2, 2, 2, 3))
    fixed[..., 2] = 5000
    per_volt = np.zeros((2, 2, 2, 2, 3))
    per_volt[0, ..., 2] = 1000
    per_volt[1, ..., 2] = -1000
    prior_axes = (axes[0] / 2, *axes[1:])
    protected = GridDomain("guard", prior_axes, fixed * 0, per_volt * 0,
                           solid=lambda point: point[0] < 0.00025)
    basis = ResponseBasis((protected, GridDomain("gap", axes, fixed, per_volt)))
    point = [0.00075, 0.0005, 0.0005]
    settings = [12.0, 5.0]
    a = basis.at_voltages(settings)
    settings[0] = 0.
    b = basis.at_voltages([1.0, 4.0])
    again = basis.at_voltages([12.0, 5.0])
    for field, difference_v in ((a, 12.0), (b, 2.0), (again, 12.0)):
        field_sample = field.sample(point, 0.0)
        assert field_sample.status == FieldStatus.VALID
        assert field_sample.electric_v_m == pytest.approx([0.0, 0.0, difference_v / 0.001],
                                                         abs=1e-10)
    assert a.sample([0.0005, 0.0005, 0.0005], 0.0).electric_v_m.tolist() == [0, 0, 0]
    assert a.sample([0.0, 0.0005, 0.0005], 0.0).status == FieldStatus.SOLID
    assert a.sample([0.002, 0.0005, 0.0005], 0.0).status == FieldStatus.OUTSIDE
    alternate = replace(basis.domains[1], fixed_v_m=fixed * 2)
    changed = replace(a, basis=ResponseBasis((alternate,)))
    assert changed.sample(point, 0.).electric_v_m[2] == pytest.approx(17000.)
    assert a.sample(point, 0.).electric_v_m[2] == pytest.approx(12000.)
    with pytest.raises(ValueError):
        replace(a, fields_v_m=changed.fields_v_m)
    with pytest.raises(ValueError):
        basis.at_voltages([True, 5])
    fixed[0, 0, 0] = np.nan
    assert basis.at_voltages([12., 5.]).sample(point, 0.).status == FieldStatus.VALID
    idle = basis.at_voltages([0, 0])
    assert np.shares_memory(idle.fields_v_m[1], basis.domains[1].fixed_v_m)
    for data in (basis.domains[1].axes_m[0], basis.domains[1].per_volt,
                 idle.fields_v_m[1], a.fields_v_m[1]):
        with pytest.raises(ValueError):
            data.setflags(write=True)
    missing = ResponseBasis((GridDomain("gap", axes, fixed, per_volt),)).at_voltages([0, 0])
    assert missing.sample(point, 0.0).status == FieldStatus.MISSING
    assert missing.sample([0.001, 0.001, 0.001], 0.0).status == FieldStatus.VALID
    per_volt[0, 0, 0, 0] = np.nan
    partial = ResponseBasis((GridDomain("gap", axes, basis.domains[1].fixed_v_m, per_volt),))
    assert partial.at_voltages([0, 1]).sample(point, 0.).status == FieldStatus.VALID
    assert partial.at_voltages([1, 0]).sample(point, 0.).status == FieldStatus.MISSING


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
    from msdesign.geometry.placement import Placement
    from research.rf_drive_scan import run as rf
    from research.static_response import run as dc

    assert rf.run_case(None, None, drives=iter(())) == dict(source=None, field=None, results=[])
    placed = Instance("rf", rf.RODS, Placement(translation_m=(.015, .015, 0.)))
    rods = Layout("rods", (placed,))
    gem, groups = native_gem(rods.electrode_geometry, surface="none", pitch_m=.00025, extent_m=(.03, .03, .011))
    assert groups == {("rf", "x"): 1, ("rf", "y"): 2}
    assert gem.count("e(1)") == gem.count("e(2)") == 2
    assert "cylinder3d(23.592,15,1,23.592,15,9,4.592)" in gem
    with pytest.raises(ValueError, match="计算区域"):
        native_gem(rods.electrode_geometry, surface="none", pitch_m=.00025, extent_m=(.02, .02, .011))
    assert "box3d(0,0,10,4,4,11)" in plate_gem(pitch_m=.00025, width_m=.004, gap_m=.01, backing_m=.001)

    # Use real request keys. Stop before staging files or launching a solver.
    def native(kind, key, prepare, *, fresh=False, **kwargs):
        return tmp_path / key / ("fresh" if fresh else "original")

    run = SimpleNamespace(simion=tmp_path / "offline.exe", fingerprint=lambda _: "fixture", native=native)
    monkeypatch.setattr(rf.simion, "native_inputs", lambda *args, **kwargs: {"seed": "fixture"})
    monkeypatch.setattr(flight, "extract", lambda work, *args, **kwargs: str(work))
    seed = tmp_path / "seed.iob"
    drives = (RFDrive(70., 1.1e6, waveform=w) for w in ("sine", "cosine"))
    a, b = rf.run_case(run, seed, drives=drives)["results"]
    assert (a["waveform"], b["waveform"]) == ("sine", "cosine")
    assert a["work"] != b["work"]

    scan = dc.run_case(run, seed, voltages_v=iter((30., 60., 30.)), fresh_a=True)
    assert scan["voltages_v"] == (30., 60., 30., 30.)
    assert scan["work"] == scan["observations"]
    first, second, reused, independent = scan["work"]
    assert first == reused and len({first, second, independent}) == 3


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
    unit = np.zeros((1, 2, 2, 2, 3))
    unit[..., 0] = 2
    basis = ResponseBasis((GridDomain("mode", axes, fixed, unit),))
    for amplitude in (70.0, 100.0):
        sampled = basis.driven_by(drive.with_amplitude_v(amplitude))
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
    field = geometry.driven_by(RFDrive(amplitude, frequency, phase, clock_zero))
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
    obs = tracing.trace_rf_reference(release, field=field, plane=plane, duration_s=8e-6)
    fine = tracing.trace_rf_reference(release, field=field, plane=plane, duration_s=8e-6,
                                      steps_per_period=64)
    assert obs.particle_id.tolist() == [17]
    assert obs.direction.tolist() == [1]
    assert obs.plane_index.tolist() == [0]
    assert transmission(release, obs) == pytest.approx(2 / 3)
    assert obs.terminal_reason == (TerminalReason.OBSERVED, TerminalReason.LOST)
    assert obs.time_s[0] == pytest.approx(outlet_time, abs=1e-12)
    assert obs.position_m[0] == pytest.approx([ref_x, ref_y, plane.z_m], abs=5e-10)
    assert obs.velocity_m_s[0] == pytest.approx([ref_vx, ref_vy, vz], abs=5e-4)
    assert obs.position_m == pytest.approx(fine.position_m, abs=5e-10)
    assert obs.velocity_m_s == pytest.approx(fine.velocity_m_s, abs=5e-4)

