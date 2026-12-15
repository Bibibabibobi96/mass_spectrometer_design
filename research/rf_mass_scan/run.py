"""有限长四极圆杆 RF-only 三组实测和离线数值对照。"""

from csv import DictReader
from itertools import product
from math import pi, sqrt
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

from msdesign.adapters import simion
from msdesign.analysis.beam import transmission
from msdesign.components.rf_multipole import CircularQuadrupole, IdealQuadrupole
from msdesign.compute.flight import prepare_basis, trace
from msdesign.fields.drive import RFDrive
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import particle_release
from msdesign.physics import ELEMENTARY_CHARGE_C, ion

RODS = CircularQuadrupole(.004, .004 * 1.148, .001, .009)
CENTER_M = .015
GRID_MM = .25
CONVERGENCE_V = 1e-7
DURATION_S = 5e-6
STEP_S = 2e-9
EXIT = ObservationPlane("rod_exit", .0089, instance="rf_quad",
                        radius_m=RODS.inscribed_radius_m, center_m=(CENTER_M, CENTER_M))
DRIVES = (RFDrive(70., 1.1e6, 0., .07e-6),
          RFDrive(70., 1.1e6, pi/2, .07e-6),
          RFDrive(100., 1.1e6, 0., .07e-6))
# 密集轴附近采样用于独立时间积分。解域含有限圆杆端部，使用无流侧边界。
XY = CENTER_M + np.linspace(-.001, .001, 21)
Z = np.linspace(.0005, .0105, 81)
PROBES = tuple(product(XY, XY, Z))


def rod_gem(geometry=RODS, pitch_mm=GRID_MM):
    nxy, nz = round(2e3 * CENTER_M/pitch_mm)+1, round(11/pitch_mm)+1
    lines = [f"pa_define({nxy},{nxy},{nz},planar,none,electrostatic,,{pitch_mm},surface=none)"]
    for index, (x, y) in enumerate(geometry.rod_centers_xy_m):
        x_mm, y_mm = 1e3*(CENTER_M+x), 1e3*(CENTER_M+y)
        top = 1e3 * geometry.rod_z_max_m
        length = 1e3 * (geometry.rod_z_max_m-geometry.rod_z_min_m)
        radius = 1e3 * geometry.rod_radius_m
        group = 1 if index < 2 else 2
        lines.append(f"e({group}) {{ fill {{ within {{ cylinder({x_mm:.12g},{y_mm:.12g},"
                     f"{top:.12g},{radius:.12g},,{length:.12g}) }} }} }}")
    return "\n".join(lines)+"\n"


def _sampled_field(work):
    with (work / "field_samples.csv").open(newline="") as stream:
        samples = list(DictReader(stream))
    actual_xyz_m = np.array([[float(row[f"{a}_mm"])*1e-3 for a in "xyz"] for row in samples])
    np.testing.assert_allclose(actual_xyz_m, PROBES, atol=1e-15, rtol=0.)
    field = np.array([[1e3*float(row[f"e{a}_v_mm"]) for a in "xyz"] for row in samples])
    field = field.reshape(len(XY), len(XY), len(Z), 3)
    return RegularGridInterpolator((XY, XY, Z), field)


def _clock_error(work, source, drive):
    with (work / "trajectory.csv").open(newline="") as stream:
        rows = list(DictReader(stream))
    index = np.array([int(row["ion"])-1 for row in rows])
    elapsed = np.array([float(row["tof_us"])*1e-6 for row in rows])
    actual = np.array([float(row["rf_voltage_v"]) for row in rows])
    expected = drive.voltage_v(source.time_s[index] + elapsed)
    np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=0.)
    return float(np.max(abs(actual-expected)))


def _reference(track, source, index, field, drive, stop_step_s):
    q_m = source.species.charge_to_mass_c_kg
    y0 = np.r_[source.position_m[index], source.velocity_m_s[index]]

    def rhs(t, state):
        electric = field(state[:3])[0] * drive.voltage_v(t)
        return np.r_[state[3:], q_m * electric]

    def exit_event(t, state):
        return state[2]-EXIT.z_m

    exit_event.direction = 1
    exit_event.terminal = True
    end = float(track.time_s[-1])
    solution = solve_ivp(rhs, (track.time_s[0], end), y0, method="DOP853",
                         rtol=1e-10, atol=(5e-13, 5e-13, 5e-13, 1e-8, 1e-8, 1e-8),
                         max_step=stop_step_s, events=exit_event, dense_output=True)
    if not solution.success or len(solution.t_events[0]) != 1:
        raise AssertionError("有限圆杆参考轨迹没有越过出口")
    return solution


def _check_case(work, source, observation, drive):
    field = _sampled_field(work)
    track_by_particle = simion.read_trajectories(work, source)
    clock = _clock_error(work, source, drive)
    peak_time = drive.time_zero_s + (pi/2-drive.phase_rad)/(2*pi*drive.frequency_hz)
    ideal = IdealQuadrupole(RODS.inscribed_radius_m, .0005, .0105).driven_by(drive)
    off_axis = np.array([.0008, .0004, .005])
    actual = field(off_axis + [CENTER_M, CENTER_M, 0.])[0] * drive.voltage_v(peak_time)
    expected = ideal.electric_v_m(off_axis, peak_time)
    # 独立理想场只判定极性和数量级；有限长度、圆杆和数值侧边界有实质差异。
    ratio = actual[:2]/expected[:2]
    assert np.all((ratio > .25) & (ratio < 1.75)), (actual, expected)

    selected = observation.select(plane=EXIT, direction=1)
    np.testing.assert_array_equal(selected.particle_id, source.particle_id)
    time_errors, position_errors, speed_errors, step_errors = [], [], [], []
    for index, track in enumerate(track_by_particle):
        reference = _reference(track, source, index, field, drive, STEP_S / 4)
        coarse = _reference(track, source, index, field, drive, STEP_S)
        ref_exit = reference.t_events[0][0]
        np.testing.assert_allclose(ref_exit, coarse.t_events[0][0], atol=2e-10, rtol=0.)
        obs_time = selected.time_s[index]
        # 阈值涵盖同一空间解再次插值和飞行步离散；不比较理想杆轨迹的绝对值。
        np.testing.assert_allclose(obs_time, ref_exit, atol=3e-9, rtol=0.)
        time_errors.append(abs(obs_time-ref_exit))
        samples = track.time_s < min(ref_exit, coarse.t_events[0][0])
        t = track.time_s[samples]
        independently_integrated = reference.sol(t).T
        position_errors.append(np.max(abs(track.position_m[samples]-independently_integrated[:, :3])))
        speed_errors.append(np.max(abs(track.velocity_m_s[samples]-independently_integrated[:, 3:])))
        step_errors.append(np.max(abs(reference.sol(t)[:3]-coarse.sol(t)[:3])))
    assert max(position_errors) < 10e-6
    assert max(speed_errors) < 20.0
    assert max(step_errors) < 0.1e-6
    assert transmission(source, selected) == 1.
    first_step = max(track_by_particle[0].time_s[1:]-track_by_particle[0].time_s[:-1])
    return dict(clock_error_v=clock, finite_to_ideal_field_ratio=ratio.tolist(),
                time_error_s=float(max(time_errors)), position_error_m=float(max(position_errors)),
                velocity_error_m_s=float(max(speed_errors)), reference_step_error_m=float(max(step_errors)),
                observed_max_step_s=float(first_step), transmission=1.,
                exit_position_m=selected.position_m.tolist(),
                terminal=[str(reason) for reason in observation.terminal_reason])


def run_case(run, seed_iob, *, namespace="rf-quad"):
    """用同一有限杆单位场和同一母群执行两相位、两振幅共三组。"""
    gem = rod_gem()
    voltages = {1: 1., 2: -1.}

    field = prepare_basis(gem, voltages, solver=simion, run=run,
                          convergence=CONVERGENCE_V, namespace=f"{namespace}/basis")
    species = ion(100., 1)
    speed = sqrt(2*2.*ELEMENTARY_CHARGE_C/species.mass_kg)
    source = particle_release(species=species, particle_id=[17, 83], weight=[1., 3.],
                              time_s=[.23e-6, .61e-6],
                              position_m=[[CENTER_M+.00004, CENTER_M+.00003, .0011],
                                          [CENTER_M-.000035, CENTER_M+.000045, .0011]],
                              velocity_m_s=[[0., 0., speed], [0., 0., speed]])
    results = []
    for rf in DRIVES:
        info = dict(seed_iob=seed_iob, carrier_pa=field, source=source,
                    rf=rf, duration_s=DURATION_S, max_step_s=STEP_S, probes_m=PROBES, quality=8)

        def materialize(work):
            return simion.flight_command(run.simion, work, **info)

        key = simion.flight_key(run.simion, planes=(EXIT,), **info)
        started = perf_counter()
        work, observation = trace(source, run=run, key=f"{namespace}/fly/{key}",
                                  prepare=materialize, tracer=simion, planes=(EXIT,), upstream=field.parent.name)
        wall_s = perf_counter()-started
        results.append(dict(work=str(work), amplitude_v=rf.amplitude_v, phase_rad=rf.phase_rad,
                            time_zero_s=rf.time_zero_s, wall_s=wall_s,
                            **_check_case(work, source, observation, rf)))
    locations = [np.array(result["exit_position_m"]) for result in results]
    assert all(np.max(abs(locations[0]-location)) > 1e-6 for location in locations[1:])
    return dict(frequency_hz=DRIVES[0].frequency_hz, field=str(field), results=results)
