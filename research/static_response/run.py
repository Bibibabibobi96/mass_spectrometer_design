"""Plate A/B/A electrostatics with caller-authorized batch and single-instance IOB."""

from time import perf_counter

import numpy as np

from msdesign.adapters import simion
from msdesign.adapters.simion import trajectories
from msdesign.adapters.simion.geometry import plate_gem
from msdesign.adapters.simion.probes import read_field_samples
from msdesign.analysis.beam.passage import terminal_counts
from msdesign.analysis.beam.comparison import paired_arrivals
from msdesign.compute.flight import trace
from msdesign.compute.scan import scan
from msdesign.fields.electric import AxialField
from msdesign.fields.plates import Plate
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.quantities import boolean, real64
from msdesign.tracing import trace_axial_reference
from msdesign.tracing.observations import recording_planes

GAP_M, WIDTH_M = .01, .004
CONVERGENCE_V = 1e-7
DURATION_S = 20e-6
STEP_S = 2e-9
SAMPLE_POINTS_M = ((0.002, 0.002, 0.003), (0.001, 0.003, 0.007))
PLANES = (ObservationPlane.axial("entrance", 0.002), ObservationPlane.axial("exit", 0.008))


def prepare(run, *, executable, namespace="static-aba", pitch_m=.00025, executable_identity=None):
    """Adjust one native array independently at each scan point."""
    gem = plate_gem(pitch_m=pitch_m, width_m=WIDTH_M, gap_m=GAP_M, backing_m=.001)
    return simion.prepare_basis(run.scope("prepare"), gem, {("plates", "lower"): 0., ("plates", "upper"): 0.},
                         executable=executable, convergence=CONVERGENCE_V,
                         namespace=f"{namespace}/plate", executable_identity=executable_identity)


def _against_reference(source, observation, path, voltage, duration_s=DURATION_S):
    actual_v, actual_field = read_field_samples(path, SAMPLE_POINTS_M)
    expected_v, field_vector = Plate(GAP_M, WIDTH_M, voltage, 0.).reference(SAMPLE_POINTS_M, axis=2)
    expected_field = np.broadcast_to(field_vector, actual_field.shape)
    # Unit solution at 1e-7 V Refine tolerance and 0.25 mm pitch.
    # Linear solution has no curvature. Allow for multigrid residuals and gradient scaling.
    np.testing.assert_allclose(actual_v, expected_v, atol=2e-3, rtol=0)
    np.testing.assert_allclose(actual_field, expected_field, atol=10.0, rtol=0)
    field = AxialField([0., GAP_M], [field_vector[2]])
    reference = trace_axial_reference(source, field, planes=observation.planes, duration_s=duration_s)
    timing_errors, velocity_errors = [], []
    for plane in observation.planes:
        obs = observation.select(plane=plane, direction=1)
        expected = reference.observation.select(plane=plane, direction=1)
        pairs = paired_arrivals(expected, obs).require_all()
        delta_v = pairs.members.difference(expected.velocity_m_s, obs.velocity_m_s)
        # Constant-acceleration interpolation error over 2 ns is well below 1 ns.
        np.testing.assert_allclose(pairs.delta_time_s, 0., atol=1e-9, rtol=0)
        np.testing.assert_allclose(delta_v, 0., atol=5., rtol=0)
        timing_errors.extend(abs(pairs.delta_time_s))
        velocity_errors.extend(abs(delta_v).ravel())
    return dict(potential_error_v=float(max(abs(actual_v-expected_v))),
                field_error_v_m=float(np.max(abs(actual_field-expected_field))),
                time_error_s=float(max(timing_errors)), velocity_error_m_s=float(max(velocity_errors)),
                terminal_counts=[row._asdict() for row in terminal_counts(observation)])


def run_case(run, seed_iob, *, executable, namespace="static-aba", pitch_m=.00025,
             voltages_v=(40., 80., 40.), source=None, planes=PLANES,
             max_step_s=STEP_S, duration_s=DURATION_S, fresh_a=False,
             compare_grid=False, compare_reference=False):
    """Run only the requested voltages. Independent A and comparisons are opt-in."""
    start = perf_counter()
    voltages = tuple(map(real64, voltages_v))
    fresh_a = boolean(fresh_a)
    if not voltages:
        if fresh_a:
            raise ValueError("Specify first voltage for independent flight")
        return dict(work=[], wall_s=[], extract_s=[], attempts=(), first_result_s=None, elapsed_s=perf_counter()-start,
                    source=source, voltages_v=(), observations=[], reused_from=[],
                    basis_prepare_wall_s=0., basis=None, grid_check=None, reference=[] if compare_reference else None)
    planes = recording_planes(planes)
    if compare_reference and not planes:
        raise ValueError("Plate comparison requires observation plane")
    pitch_m = real64(pitch_m)
    if pitch_m <= 0:
        raise ValueError("Pitch must be finite and positive")
    duration_s, max_step_s = simion.flight_interval(duration_s, max_step_s)
    before = len(run.reservations)
    started = perf_counter()
    binary = run.inputs.identify(executable)
    basis = prepare(run, executable=executable, namespace=namespace, pitch_m=pitch_m, executable_identity=binary)
    basis_elapsed = perf_counter()-started
    if source is None:
        source = ParticleRelease(species=ion(100., 1), particle_id=[17, 83],
                                  weight=[1., 3.], time_s=[0.35e-6, 0.65e-6],
                                  position_m=[[.002, .002, .001], [.001, .003, .0015]],
                                  velocity_m_s=[[0., 0., 1000.], [0., 0., 1100.]])
    fixed = simion.sweep_inputs(run.inputs, seed_iob, basis, executable=executable, executable_identity=binary)

    def measure(voltage, *, fresh):
        flight = trace(source, scope=run.scope("fly", upstream=basis.parent.name, fresh=fresh),
                       method=simion.fly, reader=trajectories, planes=planes, namespace=namespace,
                       duration_s=duration_s, max_step_s=max_step_s,
                       voltages_v={("plates", "lower"): voltage, ("plates", "upper"): 0.},
                       probes_m=SAMPLE_POINTS_M if compare_reference else (), **fixed)
        check = (_against_reference(source, flight.observation, flight.work, voltage, duration_s)
                 if compare_reference else None)
        return flight, check

    scan_voltages = voltages + (voltages[:1] if fresh_a else ())
    rows = scan(scan_voltages, measure, fresh_at=(len(voltages),) if fresh_a else ())
    results = [next(rows)]
    first = perf_counter() - start
    results.extend(rows)
    changed = prepare(run, executable=executable, namespace=namespace, pitch_m=pitch_m/2, executable_identity=binary) if compare_grid else None
    return dict(work=[str(row.result[0].work) for row in results], wall_s=[row.wall_s for row in results],
                reused_from=[row.reused_from for row in results],
                source=source, voltages_v=scan_voltages, observations=[row.result[0].observation for row in results],
                basis_prepare_wall_s=basis_elapsed, basis=str(basis),
                grid_check=str(changed) if changed else None,
                reference=[dict(row.result[1]) for row in results] if compare_reference else None,
                extract_s=[row.result[0].extract_s if row.reused_from is None else 0. for row in results],
                attempts=run.reservations[before:], first_result_s=first, elapsed_s=perf_counter()-start)
