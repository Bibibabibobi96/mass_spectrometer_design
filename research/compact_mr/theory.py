"""Offline checks for the 0858/0860 model. No native run or implicit retuning."""
from functools import cache

import numpy as np

from msdesign.assemblies.models import isochronous_drift as drift, mirror_period
from msdesign.geometry.placement import scale_factor
from msdesign.model_io import open_model
from msdesign.physics.quantities import vector
from msdesign.store.codecs.delivery import fingerprint
from msdesign.store.codecs.parameters import read_parameters
from msdesign.store.codecs.tables import read_archived_columns
from .geometry import editable_analyzer


def mirror_axis(path, voltages_v, *, scale):
    """The archived BCDE endpoints used 10 kV, z in mm and Ez in V/mm."""
    factor = scale_factor(scale)
    columns = {key: f"mirror_{key}_ez_v_per_mm" for key in "BCDE"}
    table = read_archived_columns(path, ["z_mm", *columns.values()])
    basis = {k: np.asarray(table[c])*(.1/factor) for k, c in columns.items()}
    field = sum(v*unit for v, unit in zip(vector(voltages_v, 4), basis.values(), strict=True))
    return np.array(table["z_mm"])*.001*factor, field, basis


def reference(model, base, *, scale, quadrature_order, energy_bounds_v, action_scale=1.):
    """Compare drift models on the same axis and geometry, optionally rescaling the ideal bands."""
    items = open_model(model, only=("design", "history", "baseline_drives")).items
    history = {record.name: record for record in items["history"]}

    def checked(name):
        record = history[name]
        path = base/name
        if fingerprint(path) != (record.size, record.sha256):
            raise ValueError("Reference asset revision mismatch")
        return path

    physical = read_parameters(checked("physical_model.json"))
    design = items["design"]
    if design != editable_analyzer(physical, start_bridge_m=.002, end_bridge_m=.005, share_mirror_supplies=True):
        raise ValueError("Edited design cannot inherit the archived mirror field")
    fit = read_parameters(checked("mirror.json"))
    operating = read_parameters(checked("drift_period.json"))
    drives = items["baseline_drives"].channels
    volts = [drives["analyzer/positive", k].amplitude_v for k in "BCDE"]
    biases = [drives["analyzer/"+name, "bias"].amplitude_v for name in ("outer", "inner")]
    if (volts != fit["voltages_v"] or volts != operating["voltages_v"]
            or biases != operating["stripe_seed_biases_v"]):
        raise ValueError("Model voltages differ from the frozen operating point")
    z, field, basis = mirror_axis(checked("mirror_axis_response_basis.parquet"), volts, scale=scale)
    energies = fit["energies_per_charge_v"]
    e = operating["axial_energy_per_charge_v"]
    if e != energies[1]:
        raise ValueError("The archived beam and mirror reference energies differ")
    biases = drift.scaled_barriers(e, biases, action_scale=action_scale)
    response = mirror_period.voltage_response(
        z, field, e, np.linspace(*energies[::2], 21), order=4, basis_per_m=basis,
        steps_v=dict.fromkeys(basis, .1), turning_bands_m=np.array(fit["turning_bands_mm"])*.001*scale,
        clearance_m=fit["turning_margin_mm"]*.001*scale)
    optics = design.extract("analyzer").optics.scaled(scale)
    widths = cache(optics.widths_m)
    bare = cache(lambda energy: mirror_period.sampled_period(z, field, energy))

    def section(energy, y):
        axis = bare(energy)
        a, b = drift.axial_changes(energy, widths_m=widths(y), biases_v=biases)
        return axis.reduced_action_m_sqrt_v+a, axis.reduced_period_m_v+b

    excursion = dict(entry_m=0., turn_m=optics.drift_length_m, axial_energy_v=e,
                     quadrature_order=quadrature_order)
    approximate = drift.stripe_drift(**excursion, widths_m=widths, biases_v=biases,
                                    mirror_reduced_period_m_v=response.band.reference.reduced_period_m_v)
    conserved = drift.fixed_action_return(section, **excursion, energy_bounds_v=energy_bounds_v)
    return response, approximate, conserved
