"""Single-reflection arrival sensitivity from paired flights."""

from dataclasses import replace

import numpy as np

from ..assemblies.models.time_focus import arrival_branch, compare_branches
from ..physics.quantities import real64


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
