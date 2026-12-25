"""Compare three finite rod RF-only runs with offline integration."""

from copy import deepcopy
from itertools import product
from math import ceil, pi
from time import perf_counter

import numpy as np

from msdesign.adapters import simion
from msdesign.adapters.simion import trajectories
from msdesign.adapters.simion.geometry import native_gem
from msdesign.adapters.simion.probes import sample_pa
from msdesign.adapters.simion.voltages import drive_samples
from msdesign.compute.scan import scan
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.geometry.placement import Placement
from msdesign.physics.quantities import real64
from msdesign.analysis.beam.passage import arrival_totals, terminal_counts
from msdesign.analysis.beam.comparison import paired_arrivals
from msdesign.analysis.statistics import moments
from msdesign.components.multipole import Round, round_rods
from msdesign.fields.multipole import MultipoleField
from msdesign.components.multipole.transport import exit_statistics
from msdesign.compute.flight import trace
from msdesign.fields.drive import RFDrive
from msdesign.fields.response import GridDomain, ResponseBasis
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ELEMENTARY_CHARGE_C, ion
from msdesign.physics.kinematics import speed_m_s
from msdesign.tracing import trace_field
from msdesign.tracing.observations import Recording, recording_planes

RODS = round_rods(2, .004, .004 * 1.148, .001, .009)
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
    span = geometry.aperture_m/4
    half_count = ceil(span/(.4*pitch_m))
    xy = center_m + np.linspace(-span, span, 2*half_count+1)
    end = geometry.stop_m + .0015
    return xy, np.linspace(.0005, end, ceil((end-.0005)/(.5*pitch_m))+1)


def _sampled_field(unit, xy, z, geometry=RODS, *, problem):
    unit = unit.reshape(len(xy), len(xy), len(z), 3)
    spatial, _ = geometry.balanced_response("rf_quad")
    mode, = spatial.inputs
    domain = GridDomain("bore", (xy, xy, z), np.zeros_like(unit), {mode: unit}, problem=problem)
    return ResponseBasis((domain,), spatial)


def _clock_error(samples, drive, max_step_s, ids, geometry=RODS):
    tolerance = 3e-11
    error, ranges = 0., {}
    mode = geometry.balanced_mode("rf_quad")
    positive, negative = sorted(mode, key=mode.get, reverse=True)
    for sample in samples:
        expected = drive.voltage_v(sample.time_s)
        even, odd = sample.voltages_v[positive], sample.voltages_v[negative]
        error = max(error, abs(even-expected), abs(odd+expected))
        low, high = ranges.get(sample.particle_id, (np.inf, -np.inf))
        ranges[sample.particle_id] = min(low, even), max(high, even)
    if not ranges or ranges.keys() != set(ids):
        raise ValueError("Missing measured voltages per particle")
    if error > tolerance:
        raise ValueError("Measured RF differs from specified clock or waveform")
    # A resolved peak must have a sample within half a maximum integration step.
    peak = drive.amplitude_v*np.cos(pi*drive.frequency_hz*max_step_s)
    if drive.amplitude_v and (max_step_s >= drive.period_s/2 or peak <= tolerance
                              or any(min(high, -low) < peak-tolerance for low, high in ranges.values())):
        raise ValueError("Insufficient RF data for both peaks")
    return float(error)


def _check_case(work, source, selected, drive, *, reference, tracks, geometry=RODS,
                pitch_m=PITCH_M, center_m=CENTER_M, max_step_s=STEP_S, duration_s=DURATION_S):
    xy, z = sample_axes(geometry, pitch_m, center_m)
    _, projection = geometry.balanced_response("rf_quad")
    field = reference.driven_by(geometry.group_drives("rf_quad", drive), projection=projection)
    simion.require_tracks(work, source, tracks)
    clock = _clock_error(drive_samples(tracks), drive, max_step_s, source.particle_id, geometry)
    peak = pi/2 if drive.waveform == "sine" else 0.
    peak_time = drive.time_zero_s + (peak-drive.phase_rad)/(2*pi*drive.frequency_hz)
    ideal = MultipoleField(2, geometry.aperture_m, z[0], z[-1], drive)
    off_axis = np.array([.2*geometry.aperture_m, .1*geometry.aperture_m,
                         (geometry.stop_m+geometry.start_m)/2])
    actual = field.sample(off_axis + [center_m, center_m, 0.], peak_time).electric_v_m
    expected = ideal.electric_v_m(off_axis, peak_time)
    # Use the ideal field for sign and scale only. Rods, ends and numerical boundaries differ.
    ratio = actual[:2]/expected[:2]
    if not np.all((ratio > .25) & (ratio < 1.75)):
        raise ValueError(f"Rod field polarity or magnitude mismatch {actual}, {expected}")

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
    if max(position_errors) >= 10e-6 or max(speed_errors) >= 20. or max(step_errors) >= 0.1e-6:
        raise ValueError(f"Unit-field comparison failed {position_errors}, {speed_errors}, {step_errors}")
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
    start = perf_counter()
    drives = tuple(drives)
    if not drives:
        return dict(source=source, field=None, results=[], attempts=(), first_result_s=None,
                    elapsed_s=perf_counter() - start)
    for rf in drives:
        if (type(rf) is not RFDrive or rf.stop_s is not None or type(rf.frequency_hz) is not float
                or type(rf.amplitude_v) is not float):
            raise ValueError("Expected continuous fixed-amplitude fixed-frequency RF")
    duration_s, max_step_s = simion.flight_interval(duration_s, max_step_s)
    center_m, pitch_m = real64(center_m), real64(pitch_m)
    if len(geometry.segments) != 1 or geometry.route is not None:
        raise ValueError("This axial scan uses one straight constant-aperture segment")
    if compare_reference and (geometry.order != 2 or geometry.angle_rad or geometry.changes
                              or type(geometry.profile) is not Round or geometry.segments[0].sites):
        raise ValueError("This reference checks one aligned, regular round quadrupole")
    unit = geometry.balanced_mode("rf_quad")
    pose = Placement(translation_m=(center_m, center_m, 0.))
    layout = Assembly((Mount("rf_quad", geometry, pose),)).layout("rf")
    gem = native_gem(layout.electrode_geometry, surface="none", ideal_grids=(), pitch_m=pitch_m,
                     extent_m=(2*center_m, 2*center_m, geometry.stop_m+.002))
    if exit_plane is None:
        exit_plane = ObservationPlane.axial("rod_exit", geometry.stop_m-.0001, instance="rf_quad",
                                      radius_m=geometry.aperture_m, center_xy_m=(center_m, center_m))
    planes = recording_planes((exit_plane,))
    if source is None:
        species = ion(100., 1)
        speed = speed_m_s(species, 2*ELEMENTARY_CHARGE_C)
        z0 = geometry.start_m+.0001
        source = ParticleRelease(species=species, particle_id=[17, 83], weight=[1., 3.],
                                  state_kind="flux", time_s=[.23e-6, .61e-6],
                                  position_m=[[center_m+.00004, center_m+.00003, z0],
                                              [center_m-.000035, center_m+.000045, z0]],
                                  velocity_m_s=[[0., 0., speed], [0., 0., speed]])
    before = len(run.reservations)
    binary = run.inputs.identify(executable)
    field = simion.prepare_basis(run.scope("prepare"), gem, executable=executable,
                          convergence=CONVERGENCE_V, namespace=f"{namespace}/basis", executable_identity=binary)
    fixed = simion.sweep_inputs(run.inputs, seed_iob, field, executable=executable, executable_identity=binary)
    reference = None
    if compare_reference:
        xy, z = sample_axes(geometry, pitch_m, center_m)
        probes = np.array(list(product(xy, xy, z)))
        _, response = sample_pa(run.scope("read", upstream=field.parent.name), executable, field, probes,
                                voltages_v=unit)
        reference = _sampled_field(response, xy, z, geometry,
                                   problem=fixed["dependencies"][str(field.resolve())])

    def measure(rf, *, fresh):
        flight = trace(source, scope=run.scope("fly", upstream=field.parent.name, fresh=fresh),
                       method=simion.fly, reader=trajectories, planes=planes, namespace=f"{namespace}/fly",
                       recording=None if compare_reference else Recording(planes),
                       drives=geometry.group_drives("rf_quad", rf), drive_record=compare_reference,
                       duration_s=duration_s, max_step_s=max_step_s,
                       with_tracks=compare_reference, **fixed)
        analysis = perf_counter()
        result = dict(work=str(flight.work), amplitude_v=rf.amplitude_v, phase_rad=rf.phase_rad, polarity=rf.polarity,
                      frequency_hz=rf.frequency_hz, time_zero_s=rf.time_zero_s, waveform=rf.waveform)
        selected = flight.observation.select(plane=exit_plane, direction=1)
        totals = arrival_totals(source, selected)
        result.update(population=totals.population, arrivals=totals.parents, transmission=totals.parent_fraction)
        if compare_reference:
            first = selected.select(plane=exit_plane, direction=1, crossing=1)
            beam, phase = exit_statistics(first, placement=pose, rf=rf, min_axial_speed_m_s=0.)
            result.update(exit_covariance=beam.statistics.covariance.tolist(), carrier_phase=phase._asdict())
            result.update(_check_case(flight.work, source, selected, rf, reference=reference, tracks=flight.tracks,
                          geometry=geometry, center_m=center_m, pitch_m=pitch_m,
                          max_step_s=max_step_s, duration_s=duration_s))
        return flight.observation, result, flight.extract_s, perf_counter() - analysis

    results = []
    for row in scan(drives, measure):
        obs, summary, extract_s, analysis_s = row.result
        results.append(dict(deepcopy(summary) if row.reused_from is not None else summary,
                            extract_s=extract_s if row.reused_from is None else 0.,
                            analysis_s=analysis_s if row.reused_from is None else 0.,
                            observation=obs, wall_s=row.wall_s, reused_from=row.reused_from))
        if len(results) == 1:
            first = perf_counter() - start
    return dict(source=source, field=str(field), results=results, attempts=run.reservations[before:],
                first_result_s=first, elapsed_s=perf_counter() - start)
