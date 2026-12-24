"""Independent circular-rod screen and optional overlay on caller-owned axes."""

import numpy as np

from msdesign.analysis.fields.harmonics import Ring, angular_harmonics
from msdesign.components.multipole import round_rods
from msdesign.components.multipole.quality import planar_ratios
from msdesign.fields.planar import CircularSection
from msdesign.geometry.material import section
from msdesign.geometry.placement import Placement


def screen(order, ratio, *, nodes, fraction, count, start_rad, residual_v, tolerance_v):
    """4 mm bore radius, 20 mm grounded shield and 100 V per polarity."""
    r = .004
    guide = round_rods(order, r, r*ratio, -.005, .005)
    problem = CircularSection.from_slice(guide.electrodes, {"even": 100., "odd": -100.},
                                         z_m=0., shield_m=.020, shield_v=0.)
    rings = [Ring((0., 0., 0.), scale*r, count, start_rad) for scale in (.65, .8)]
    values, _, error = problem.sample(np.stack([ring.positions_m[:,:2] for ring in rings]),
                                      nodes=nodes, source_fraction=fraction, residual_limit_v=residual_v)
    spectra = [angular_harmonics(ring, v, max_order=5*order, time_s=0.,
                                 condition=f"DC +/-100 V, order {order}, a/r0={ratio}")
               for ring, v in zip(rings, values, strict=True)]
    return guide, planar_ratios(spectra, order, reference_m=r, noise_v=residual_v,
                                coefficient_tolerance_v=tolerance_v), error


def overlay(ax, guide, ratios, axis_m):
    """Display an existing screen without solving or changing any operating conditions."""
    from msdesign.visualization.plots.spatial import Section
    limits = axis_m[0], axis_m[-1]
    frame = Placement()
    view = Section(ax, frame, u_limits_m=limits, v_limits_m=limits, title="Conductors and probe rings")
    layers = {e.body.name: view.material(axis_m, axis_m, section(e.body, frame, axis_m, axis_m),
                                         label=e.body.name) for e in guide.electrodes}
    for row in ratios:
        ring = row.spectrum.ring
        layers[ring] = view.points(ring.positions_m, label=f"R = {ring.radius_m*1e3:g} mm")
    return layers
