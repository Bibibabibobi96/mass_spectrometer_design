"""有限长四极圆杆 RF-only 三组实测和离线数值对照。"""

from itertools import product
from math import ceil, pi, sqrt
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from msdesign.adapters import simion
from msdesign.adapters.simion.geometry import native_gem
from msdesign.adapters.simion.probes import read_field_samples
from msdesign.geometry.layout import Instance, Layout
from msdesign.geometry.placement import Placement
from msdesign.physics.quantities import real64
from msdesign.analysis.beam import terminal_counts, transmission
from msdesign.components.rf_multipole import CircularQuadrupole, IdealQuadrupole
from msdesign.compute.flight import prepare_basis, trace
from msdesign.fields.drive import DriveTable, RFDrive
from msdesign.fields.response import GridDomain, ResponseBasis
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ELEMENTARY_CHARGE_C, ion

RODS = CircularQuadrupole(.004, .004 * 1.148, .001, .009)
CENTER_M = .015
PITCH_M = .00025
CONVERGENCE_V = 1e-7
DURATION_S = 5e-6
STEP_S = 2e-9
DRIVES = (RFDrive(70., 1.1e6, 0., .07e-6),
          RFDrive(70., 1.1e6, pi/2, .07e-6),
          RFDrive(100., 1.1e6, 0., .07e-6))


def sample_axes(geometry, pitch_m, center_m):
    """Probe spacing follows the PA pitch, with 0.1/0.125 mm at the reference grid."""
    span = geometry.inscribed_radius_m/4
    half_count = ceil(span/(.4*pitch_m))
    xy = center_m + np.linspace(-span, span, 2*half_count+1)
    end = geometry.rod_z_max_m + .0015
    return xy, np.linspace(.0005, end, ceil((end-.0005)/(.5*pitch_m))+1)


def _sampled_field(work, xy, z, drive):
    _, unit = read_field_samples(work, list(product(xy, xy, z)))
    unit = unit.reshape(len(xy), len(xy), len(z), 3)
    mode = ("rf_quad", "balanced")
    domain = GridDomain("bore", (xy, xy, z), np.zeros_like(unit), {mode: unit})
    return ResponseBasis((domain,)).driven_by(DriveTable({mode: drive}))


def _clock_error(tracks, drive):
    errors = []
    if tracks.rf_voltage_v is None:
        raise ValueError("缺少逐步 RF 电压记录")
    for track, voltage in zip(tracks.tracks, tracks.rf_voltage_v, strict=True):
        expected = drive.voltage_v(track.time_s)
        np.testing.assert_allclose(voltage, expected, atol=3e-11, rtol=0.)
        errors.append(np.max(abs(voltage-expected)))
    return float(max(errors))


def _reference(track, source, index, field, stop_step_s, exit_plane):
    q_m = source.species.charge_to_mass_c_kg
    y0 = np.r_[source.position_m[index], source.velocity_m_s[index]]

    def rhs(t, state):
        electric = field.sample(state[:3], t).electric_v_m
        if electric is None:
            raise ValueError("四极参考轨迹超出有效采样场")
        return np.r_[state[3:], q_m * electric]

    def exit_event(t, state):
        return state[2]-exit_plane.z_m

    exit_event.direction = 1
    exit_event.terminal = True
    end = float(track.time_s[-1])
    solution = solve_ivp(rhs, (track.time_s[0], end), y0, method="DOP853",
                         rtol=1e-10, atol=(5e-13, 5e-13, 5e-13, 1e-8, 1e-8, 1e-8),
                         max_step=stop_step_s, events=exit_event, dense_output=True)
    if not solution.success or len(solution.t_events[0]) != 1:
        raise AssertionError("有限圆杆参考轨迹没有越过出口")
    return solution


def _check_case(work, source, observation, drive, *, tracks=None, geometry=RODS,
                pitch_m=PITCH_M, center_m=CENTER_M, max_step_s=STEP_S):
    xy, z = sample_axes(geometry, pitch_m, center_m)
    field = _sampled_field(work, xy, z, drive)
    tracks = tracks if tracks is not None else simion.read_trajectories(work, source)
    clock = _clock_error(tracks, drive)
    track_by_particle = tracks.tracks
    peak = pi/2 if drive.waveform == "sine" else 0.
    peak_time = drive.time_zero_s + (peak-drive.phase_rad)/(2*pi*drive.frequency_hz)
    ideal = IdealQuadrupole(geometry.inscribed_radius_m, z[0], z[-1]).driven_by(drive)
    off_axis = np.array([.2*geometry.inscribed_radius_m, .1*geometry.inscribed_radius_m,
                         (geometry.rod_z_max_m+geometry.rod_z_min_m)/2])
    actual = field.sample(off_axis + [center_m, center_m, 0.], peak_time).electric_v_m
    expected = ideal.electric_v_m(off_axis, peak_time)
    # 独立理想场只判定极性和数量级；有限长度、圆杆和数值侧边界有实质差异。
    ratio = actual[:2]/expected[:2]
    assert np.all((ratio > .25) & (ratio < 1.75)), (actual, expected)

    exit_plane, = observation.planes
    selected = observation.select(plane=exit_plane, direction=1)
    event_rows = selected.event_rows_in_birth_order()
    time_errors, position_errors, speed_errors, step_errors = [], [], [], []
    for index, track in enumerate(track_by_particle):
        reference = _reference(track, source, index, field, max_step_s / 4, exit_plane)
        coarse = _reference(track, source, index, field, max_step_s, exit_plane)
        ref_exit = reference.t_events[0][0]
        np.testing.assert_allclose(ref_exit, coarse.t_events[0][0], atol=2e-10, rtol=0.)
        obs_time = selected.time_s[event_rows[index]]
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
    steps = [float(np.diff(t.time_s).max()) for t in track_by_particle]
    return dict(clock_error_v=clock, finite_to_ideal_field_ratio=ratio.tolist(),
                time_error_s=float(max(time_errors)), position_error_m=float(max(position_errors)),
                velocity_error_m_s=float(max(speed_errors)), reference_step_error_m=float(max(step_errors)),
                observed_max_step_s=max(steps), particle_max_step_s=steps, transmission=1.,
                exit_position_m=selected.position_m[event_rows].tolist(),
                terminal_counts=[row._asdict() for row in terminal_counts(observation)])


def run_case(run, seed_iob, *, namespace="rf-quad", geometry=RODS, center_m=CENTER_M,
             pitch_m=PITCH_M, drives=DRIVES, source=None, exit_plane=None,
             max_step_s=STEP_S, duration_s=DURATION_S, compare_reference=False):
    """Change one drive or scan several on the same unit response and experiment clock."""
    drives = tuple(drives)
    if not drives:
        return dict(source=source, field=None, results=[])
    for rf in drives:
        simion.require_continuous_rf(rf)
    center_m, pitch_m = real64(center_m), real64(pitch_m)
    if center_m <= geometry.inscribed_radius_m + 2 * geometry.rod_radius_m:
        raise ValueError("四极圆杆须位于求场区域内")
    pose = Placement(translation_m=(center_m, center_m, 0.))
    layout = Layout("rf", (Instance("rf_quad", geometry, pose),))
    gem = native_gem(layout.electrode_geometry, surface="none", ideal_grids=(), pitch_m=pitch_m,
                               extent_m=(2*center_m, 2*center_m, geometry.rod_z_max_m+.002))
    if exit_plane is None:
        exit_plane = ObservationPlane.axial("rod_exit", geometry.rod_z_max_m-.0001, instance="rf_quad",
                                      radius_m=geometry.inscribed_radius_m, center_xy_m=(center_m, center_m))
    if source is None:
        species = ion(100., 1)
        speed = sqrt(4*ELEMENTARY_CHARGE_C/species.mass_kg)
        z0 = geometry.rod_z_min_m+.0001
        source = ParticleRelease(species=species, particle_id=[17, 83], weight=[1., 3.],
                                  time_s=[.23e-6, .61e-6],
                                  position_m=[[center_m+.00004, center_m+.00003, z0],
                                              [center_m-.000035, center_m+.000045, z0]],
                                  velocity_m_s=[[0., 0., speed], [0., 0., speed]])
    binary = run.fingerprint(run.simion)
    unit = geometry.balanced_mode("rf_quad")
    field = prepare_basis(gem, unit, solver=simion, run=run,
                          convergence=CONVERGENCE_V, namespace=f"{namespace}/basis", executable_identity=binary)
    programs = simion.programs()
    deps = simion.native_inputs(seed_iob, field, identify=run.fingerprint)
    probes = ()
    if compare_reference:
        xy, z = sample_axes(geometry, pitch_m, center_m)
        probes = np.array(list(product(xy, xy, z)))
    results = []
    for rf in drives:
        started = perf_counter()
        work, observation, *tracks = trace(source, run=run, tracer=simion, planes=(exit_plane,),
            namespace=f"{namespace}/fly", upstream=field.parent.name, dependencies=deps, executable_identity=binary, program_ids=programs,
            seed_iob=seed_iob, carrier_pa=field, rf=rf, duration_s=duration_s,
            max_step_s=max_step_s, probes_m=probes, with_tracks=compare_reference)
        result = dict(work=str(work), amplitude_v=rf.amplitude_v, phase_rad=rf.phase_rad, polarity=rf.polarity,
                      frequency_hz=rf.frequency_hz, time_zero_s=rf.time_zero_s, waveform=rf.waveform,
                      wall_s=perf_counter()-started, observation=observation)
        if compare_reference:
            result.update(_check_case(work, source, observation, rf, tracks=tracks[0],
                          geometry=geometry, center_m=center_m, pitch_m=pitch_m, max_step_s=max_step_s))
        results.append(result)
    return dict(source=source, field=str(field), results=results)
