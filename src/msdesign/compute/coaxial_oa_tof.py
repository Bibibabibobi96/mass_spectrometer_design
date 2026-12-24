"""Coaxial arrival from a local expansion or paired continuous flights."""

from dataclasses import asdict, replace
from functools import partial

import numpy as np

from ..analysis.beam.passage import directed_crossings, segment_times
from ..analysis.detection.incidents import Incidents
from ..analysis.optics.focus import fit_spread
from ..analysis.search import local_search
from ..analysis.selection import Assessment, select
from ..analysis.statistics import moments
from ..assemblies.models.reflection_path import reflection_path
from ..assemblies.models.time_focus import arrival_branch, compare_branches
from ..particles.release import named_groups
from ..physics.quantities import real64, vector
from ..tracing.snapshots import SampleStatus
from ..tracing.terminal import State
from .iteration import iterate
from .scan import scan


def arrival_slope(instrument, source, *, tracer, stop_s, delta_z_m=None, delta_vz_m_s=None,
                  plane=("detector", "incident"), direction=-1, crossing=1, base_trace=None):
    """Differentiate arrival at fixed birth time in s/m (z) or s²/m (vz)."""
    if (delta_z_m is None) == (delta_vz_m_s is None):
        raise ValueError("Choose position or velocity perturbation exclusively")
    if delta_z_m is not None:
        column_name, delta, variable, unit = "position_m", delta_z_m, "birth_z_m", "s/m"
    else:
        column_name, delta, variable, unit = "velocity_m_s", delta_vz_m_s, "birth_vz_m_s", "s²/m"
    delta = real64(delta)
    if delta/2 <= 0 or crossing is None:
        raise ValueError("Specify positive finite perturbation and unique crossing")
    options = instrument.axial_inputs()
    by_scale = []
    original_ids = set(source.particle_id.tolist())
    method = None
    reference = replace(source, role="reference")
    values = getattr(source, column_name)[:, 2]
    for sign in (-1, 1):
        half = values + sign*(delta/2)
        if np.any((half == values) | (half == values + sign*delta)):
            raise ValueError("Birth precision cannot resolve both perturbations")
    for step in (0., -delta, delta, -delta/2, delta/2):
        births = reference.shifted(**{column_name: (0., 0., step)}) if step else source
        if step == 0. and base_trace is not None:
            trace = base_trace
        else:
            trace = tracer(births, stop_s=stop_s, **options)
        trace.require_conditions(stop_s=stop_s, **options)
        if method is not None and trace.observation.method != method:
            raise ValueError("Reference and perturbation require same tracer")
        method = trace.observation.method
        trace.observation.require_recorded_window()
        arrivals = trace.observation.select(plane=plane, direction=direction, crossing=crossing)
        arrivals.source.require_same_births(births)
        accepted, branches = arrival_branch(trace, arrivals)
        by_scale.append((accepted, branches))
    return compare_branches(by_scale, original_ids, step=delta, variable=variable, unit=unit)


def joint_focus(instrument, species, state, *, variable, order, velocity_gradient_s_inv=0.):
    """Expand from one actual extraction state on the experiment clock, with fixed transverse velocity."""
    exit, visit, planes, switches = instrument.plateau_responses(
        species, state, variable=variable, order=order, velocity_gradient_s_inv=velocity_gradient_s_inv)
    plane = planes["oa", "exit_grid"]
    position, velocity = exit.exit_ray(start_xy_m=state.position_m[:2],
                                       transverse_velocity_m_s=state.velocity_m_s[:2], exit_z_m=plane.z_m)
    if not plane.in_aperture(position[0]):
        raise ValueError("Reference misses the OA exit")
    entrance = planes["mirror", "entrance"]
    path = reflection_path(species, time_s=exit.time_s, position_m=position, velocity_m_s=velocity,
                           visits=[(entrance, visit.energy_v, visit.round_trip_s)],
                           target=planes["detector", "incident"], direction=-1)
    if any(exit.time_s[0] <= edge <= path.time_s[-1, 0] for edge in switches):
        raise ValueError("Mirror or drift switch requires continuous propagation")
    return path


def translation_fit(instrument, snapshot, *, motions, lower_m, upper_m, scales_m, rank_tolerance,
                    preserve=None):
    """Predict minimum spread using every ion at a single extraction instant. Shifts are relative."""
    source = snapshot.source
    source.require_population()
    source.rows_for(snapshot.particle_ids, coverage="complete")
    if (len(snapshot.time_s) != 1 or snapshot.velocity_m_s is None
            or not np.all(snapshot.status == SampleStatus.PRESENT)):
        raise ValueError("Need one complete extraction snapshot with velocities")
    motions = tuple(motions)
    times, response = [], []
    for position, velocity in zip(snapshot.position_m[0], snapshot.velocity_m_s[0], strict=True):
        state = State(snapshot.time_s[0], position, velocity)
        path = joint_focus(instrument, source.species, state, variable="position", order=1)
        times.append(path.time_s[-1, 0])
        response.append(path.translation_slopes(*motions))
    return fit_spread(times, np.stack(response), weights=source.weight[snapshot.parent_rows],
                      lower=lower_m, upper=upper_m, scales=scales_m, rank_tolerance=rank_tolerance,
                      preserve=preserve)


def pulse_intervals(observation, *, pulse):
    """Four time contributions for the first complete single-reflection branch."""
    path = ((("oa", "exit_grid"), 1), (("mirror", "entrance"), 1),
            (("mirror", "entrance"), -1), (("detector", "incident"), -1))
    result = segment_times(observation, directed_crossings(path), origin_s=pulse.start_s)
    # A turnaround inside the OA is not another mirror visit.
    _, repeated = observation.crossing_rows(plane=("mirror", "entrance"), direction=1, crossing=2)
    if np.intersect1d(observation.particle_id[repeated], result.particle_ids).size:
        raise ValueError("Additional mirror visit before detection")
    if pulse.stop_s is not None and np.any(result.duration_s[:, 0] >= pulse.stop_s-pulse.start_s):
        raise ValueError("Selected arrivals did not exit during the extraction pulse")
    return result


def _arrivals(inputs, source, tracer, stop_s):
    flight = tracer(source, stop_s=stop_s, **inputs)
    source.require_same_births(flight.observation.source)
    flight.require_conditions(stop_s=stop_s, **inputs)
    plane, direction = inputs["stop_on"]
    return flight, Incidents(observation=flight.observation, plane=plane, direction=direction, crossing=1,
                             gate_s=(float(min(source.time_s)), stop_s), end_on=("domain_exit",))


def _tune(source, instrument_at, tracer, stop_s, suggest, limit, drift_m, *, fresh):
    def measure(point):
        instrument = instrument_at(drift_m, point[0])
        flight, arrivals = _arrivals(instrument.axial_inputs(), source, tracer, stop_s)
        totals = arrivals.totals
        if totals.parents.count != totals.population.count:
            return Assessment("incomplete", reason="missing arrivals in the observation window")
        intervals = pulse_intervals(flight.observation, pulse=instrument.extraction_pulse)
        return Assessment("measured", (np.ptp(intervals.duration_s.sum(axis=1)),))

    return iterate(suggest, use="rank", limit=limit, measure=measure)


def _history(tune, drift_m, *, fresh):
    result = tune(drift_m, fresh=fresh)
    return tuple((p, asdict(a)) for p, a in result.measurements.items())


def focus_scan(source, *, instrument_at, tracer, drifts_m, start_v, bounds_v, step_v, resolution_v,
               limit, stop_s, dispatch=None):
    """Independent lengths, ordered voltage updates within each length."""
    source.require_population()
    suggest = partial(local_search, start=(start_v,), bounds=(bounds_v,), steps=(step_v,),
                      resolution=(resolution_v,), direction="min")
    tune = partial(_tune, source, instrument_at, tracer, stop_s, suggest, limit)
    if dispatch is not None:
        tune = partial(_history, tune)
    rows = {}
    for row in scan(map(real64, drifts_m), tune, dispatch=dispatch):
        if dispatch is not None:
            history = ((p, Assessment(**a)) for p, a in row.result)
            restored = (rows[row.reused_from].result if row.reused_from is not None else
                        iterate(suggest, use="rank", limit=limit, history=history))
            row = row._replace(result=restored)
        rows[row.position] = row
    rows = tuple(rows.values())
    best = []
    for row in rows:
        inner = row.result
        if inner.reason != "resolution_reached":
            best.append(Assessment("incomplete", reason=inner.reason))
        else:
            best.append(min(inner.measurements.values(), key=lambda a: a.values))
    return rows, select(best, mode="single", directions=("min",))


def operating_scan(sources, *, instrument_at, tracer, candidates, stop_s, minimum_transmission,
                   max_tube_m):
    """One design and voltage for every cohort. Rank worst window transmission and time sigma."""
    groups = named_groups(sources)
    minimum, length = real64(minimum_transmission), real64(max_tube_m)
    if not groups or not 0 <= minimum <= 1 or length <= 0:
        raise ValueError("Specify populations, a minimum fraction and a positive length limit")

    for source in groups.values():
        source.require_population()

    def measure(point, *, fresh):
        drift, voltage = point
        instrument = instrument_at(drift, voltage)
        if instrument.design.tube.length_m > length:
            return Assessment("invalid_design", reason="tube length exceeds limit"), ()
        records, sigmas, fractions, requirements = [], [], [], []
        inputs, pulse = instrument.axial_inputs(), instrument.extraction_pulse
        for source in groups.values():
            flight, arrival = _arrivals(inputs, source, tracer, stop_s)
            outcomes = arrival.outcomes
            totals = outcomes.totals()
            if totals.bounds is None:
                raise ValueError("Each population requires positive total weight")
            intervals = pulse_intervals(flight.observation, pulse=pulse)
            sigma = None
            if totals.passed.weight:
                delays = intervals.duration_s.sum(axis=1)
                sigma = float(moments(delays, weights=intervals.weights).sigma[0])
                sigmas.append(sigma)
            low, high = totals.bounds
            requirements.append(True if low >= minimum else False if high < minimum else None)
            if not (totals.pending.weight or totals.missing.weight):
                fractions.append(low)
            records.append((outcomes, intervals, sigma))
        worst = max(sigmas) if len(sigmas) == len(groups) else None
        complete = len(fractions) == len(groups)
        values = (min(fractions), worst) if complete else (None, None)
        return Assessment("measured", values, tuple(requirements)), tuple(records)

    trials = tuple(scan((vector(point, 2) for point in candidates), measure))
    choice = select((trial.result[0] for trial in trials), mode="pareto", directions=("max", "min"))
    return trials, choice
