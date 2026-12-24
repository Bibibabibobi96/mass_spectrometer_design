"""Coaxial arrival from a local expansion or paired continuous flights."""

from dataclasses import replace

import numpy as np

from ..analysis.optics.focus import fit_spread
from ..assemblies.models.reflection_path import reflection_path
from ..assemblies.models.time_focus import arrival_branch, compare_branches
from ..physics.quantities import real64
from ..tracing.snapshots import SampleStatus
from ..tracing.terminal import State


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
    axial_field, options = instrument.axial_inputs()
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
            trace = tracer(births, axial_field, stop_s=stop_s, **options)
        trace.require_conditions(axial_field, stop_s=stop_s, **options)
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
