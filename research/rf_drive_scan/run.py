"""有限长四极圆杆 RF-only 三组实测和离线数值对照。"""

from copy import deepcopy
from itertools import product
from math import ceil, pi

import numpy as np

from msdesign.adapters import simion
from msdesign.adapters.simion.geometry import native_gem
from msdesign.adapters.simion.probes import read_field_samples
from msdesign.compute.scan import scan
from msdesign.geometry.layout import Instance, Layout
from msdesign.geometry.placement import Placement
from msdesign.physics.quantities import real64
from msdesign.analysis.beam import arrival_totals, terminal_counts
from msdesign.analysis.comparison import paired_arrivals
from msdesign.analysis.population import moments
from msdesign.components.rf_multipole import CircularQuadrupole, IdealQuadrupole
from msdesign.components.rf_multipole.transport import exit_statistics
from msdesign.compute.flight import prepare_basis, trace
from msdesign.fields.drive import RFDrive
from msdesign.fields.response import GridDomain, ResponseBasis
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ELEMENTARY_CHARGE_C, ion
from msdesign.physics.kinematics import speed_m_s
from msdesign.tracing import trace_field
from msdesign.tracing.observations import recording_planes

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


def _sampled_field(work, xy, z, drive, geometry=RODS):
    _, unit = read_field_samples(work, list(product(xy, xy, z)))
    unit = unit.reshape(len(xy), len(xy), len(z), 3)
    table = geometry.group_drives("rf_quad", drive)
    mode, = table.channels
    domain = GridDomain("bore", (xy, xy, z), np.zeros_like(unit), {mode: unit})
    return ResponseBasis((domain,), table.wiring).driven_by(table)


def _clock_error(tracks, drive, max_step_s):
    if not tracks.tracks or tracks.rf_voltage_v is None:
        raise ValueError("缺少逐步 RF 电压记录")
    tolerance = 3e-11
    error, low, high = 0., np.inf, -np.inf
    for track, voltage in zip(tracks.tracks, tracks.rf_voltage_v, strict=True):
        expected = drive.voltage_v(track.time_s)
        error = max(error, np.max(abs(voltage-expected)))
        low, high = min(low, voltage.min()), max(high, voltage.max())
    if error > tolerance:
        raise ValueError("实测 RF 与指定时钟或波形不符")
    # A resolved peak must have a sample within half a maximum integration step.
    peak = drive.amplitude_v*np.cos(pi*drive.frequency_hz*max_step_s)
    if drive.amplitude_v and (max_step_s >= drive.period_s/2 or peak <= tolerance
                              or min(high, -low) < peak-tolerance):
        raise ValueError("RF 记录不足以核对正负峰值")
    return float(error)


def _check_case(work, source, selected, drive, *, tracks=None, geometry=RODS,
                pitch_m=PITCH_M, center_m=CENTER_M, max_step_s=STEP_S, duration_s=DURATION_S):
    xy, z = sample_axes(geometry, pitch_m, center_m)
    field = _sampled_field(work, xy, z, drive, geometry)
    tracks = tracks if tracks is not None else simion.read_trajectories(work, source)
    simion.require_tracks(work, source, tracks)
    clock = _clock_error(tracks, drive, max_step_s)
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

    exit_plane, _, _ = selected.event_scope()
    times = {track.particle_id: track.time_s for track in tracks.tracks}

    def integrate(step):
        result = trace_field(source, field, planes=(exit_plane,), stop_on=(exit_plane.key, 1),
                             duration_s=duration_s, max_step_s=step, sample_times_s=times)
        arrivals = result.observation.select(plane=exit_plane, direction=1)
        return arrivals, result.tracks

    ref_exit, reference = integrate(max_step_s / 4)
    coarse_exit, coarse = integrate(max_step_s)
    convergence = paired_arrivals(ref_exit, coarse_exit).require_all()
    np.testing.assert_allclose(convergence.delta_time_s, 0., atol=2e-10, rtol=0.)
    pairs = paired_arrivals(ref_exit, selected).require_all()
    # The comparison includes interpolation of a finite field and discrete native steps.
    np.testing.assert_allclose(pairs.delta_time_s, 0., atol=3e-9, rtol=0.)
    timing = moments(pairs.delta_time_s, weights=pairs.members.weights)
    position_errors, speed_errors, step_errors = [], [], []
    for track, fine, rough in zip(tracks.tracks, reference, coarse, strict=True):
        count = np.searchsorted(track.time_s, min(fine.end.stop_s, rough.end.stop_s))
        before = slice(0, count)
        np.testing.assert_array_equal(track.time_s[before], fine.time_s[before])
        np.testing.assert_array_equal(track.time_s[before], rough.time_s[before])
        position_errors.append(np.max(abs(track.position_m[before]-fine.position_m[before])))
        speed_errors.append(np.max(abs(track.velocity_m_s[before]-fine.velocity_m_s[before])))
        step_errors.append(np.max(abs(fine.position_m[before]-rough.position_m[before])))
    assert max(position_errors) < 10e-6
    assert max(speed_errors) < 20.0
    assert max(step_errors) < 0.1e-6
    steps = [float(np.diff(t.time_s).max()) for t in tracks.tracks]
    return dict(clock_error_v=clock, finite_to_ideal_field_ratio=ratio.tolist(),
                time_error_s=float(max(abs(pairs.delta_time_s))), position_error_m=float(max(position_errors)),
                time_bias_s=float(timing.mean[0]), time_sigma_s=float(timing.sigma[0]),
                velocity_error_m_s=float(max(speed_errors)), reference_step_error_m=float(max(step_errors)),
                observed_max_step_s=max(steps), particle_max_step_s=steps,
                exit_position_m=selected.position_m[pairs.members.right_rows].tolist(),
                terminal_counts=[row._asdict() for row in terminal_counts(selected)])


def run_case(run, seed_iob, *, executable, namespace="rf-quad", geometry=RODS, center_m=CENTER_M,
             pitch_m=PITCH_M, drives=DRIVES, source=None, exit_plane=None,
             max_step_s=STEP_S, duration_s=DURATION_S, compare_reference=False):
    """Change one drive or scan several on the same unit response and experiment clock."""
    drives = tuple(drives)
    if not drives:
        return dict(source=source, field=None, results=[])
    for rf in drives:
        simion.require_continuous_rf(rf)
    duration_s, max_step_s = simion.flight_interval(duration_s, max_step_s)
    center_m, pitch_m = real64(center_m), real64(pitch_m)
    if center_m <= geometry.inscribed_radius_m + 2 * geometry.rod_radius_m:
        raise ValueError("四极圆杆须位于求场区域内")
    pose = Placement(translation_m=(center_m, center_m, 0.))
    layout = Layout("rf", (Instance("rf_quad", pose, electrodes=geometry.electrodes, planes=geometry.planes),))
    gem = native_gem(layout.electrode_geometry, surface="none", ideal_grids=(), pitch_m=pitch_m,
                               extent_m=(2*center_m, 2*center_m, geometry.rod_z_max_m+.002))
    if exit_plane is None:
        exit_plane = ObservationPlane.axial("rod_exit", geometry.rod_z_max_m-.0001, instance="rf_quad",
                                      radius_m=geometry.inscribed_radius_m, center_xy_m=(center_m, center_m))
    planes = recording_planes((exit_plane,))
    if source is None:
        species = ion(100., 1)
        speed = speed_m_s(species, 2*ELEMENTARY_CHARGE_C)
        z0 = geometry.rod_z_min_m+.0001
        source = ParticleRelease(species=species, particle_id=[17, 83], weight=[1., 3.],
                                  state_kind="flux", time_s=[.23e-6, .61e-6],
                                  position_m=[[center_m+.00004, center_m+.00003, z0],
                                              [center_m-.000035, center_m+.000045, z0]],
                                  velocity_m_s=[[0., 0., speed], [0., 0., speed]])
    binary = run.inputs.identify(executable)
    unit = geometry.balanced_mode("rf_quad")
    field = prepare_basis(gem, unit, solver=simion, run=run, executable=executable,
                          convergence=CONVERGENCE_V, namespace=f"{namespace}/basis", executable_identity=binary)
    fixed = simion.sweep_inputs(run.inputs, seed_iob, field, executable=executable, executable_identity=binary)
    probes = ()
    if compare_reference:
        xy, z = sample_axes(geometry, pitch_m, center_m)
        probes = np.array(list(product(xy, xy, z)))

    def measure(rf, *, fresh):
        flight = trace(source, run=run, tracer=simion, planes=planes,
                       namespace=f"{namespace}/fly", upstream=field.parent.name, rf=rf,
                       duration_s=duration_s, max_step_s=max_step_s, probes_m=probes,
                       with_tracks=compare_reference, fresh=fresh, **fixed)
        result = dict(work=str(flight.work), amplitude_v=rf.amplitude_v, phase_rad=rf.phase_rad, polarity=rf.polarity,
                      frequency_hz=rf.frequency_hz, time_zero_s=rf.time_zero_s, waveform=rf.waveform)
        selected = flight.observation.select(plane=exit_plane, direction=1)
        totals = arrival_totals(source, selected)
        result.update(population=totals.population, arrivals=totals.parents, transmission=totals.parent_fraction)
        if compare_reference:
            first = selected.select(plane=exit_plane, direction=1, crossing=1)
            beam, phase = exit_statistics(first, placement=pose, rf=rf, min_axial_speed_m_s=0.)
            result.update(exit_covariance=beam.statistics.covariance.tolist(), carrier_phase=phase._asdict())
            result.update(_check_case(flight.work, source, selected, rf, tracks=flight.tracks,
                          geometry=geometry, center_m=center_m, pitch_m=pitch_m,
                          max_step_s=max_step_s, duration_s=duration_s))
        return flight.observation, result

    results = []
    for row in scan(drives, measure):
        obs, summary = row.result
        results.append(dict(deepcopy(summary) if row.reused_from is not None else summary,
                            observation=obs, wall_s=row.wall_s, reused_from=row.reused_from))
    return dict(source=source, field=str(field), results=results)
