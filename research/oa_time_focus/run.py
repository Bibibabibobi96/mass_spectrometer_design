"""Run an idealized continuous experiment, or project the named mechanical examples."""

from pathlib import Path
import json

import numpy as np
from msdesign.analysis.beam.passage import arrival_totals, event_delays
from msdesign.analysis.statistics import moments
from msdesign.analysis.uncertainty import error_budget
from msdesign.assemblies.designs.coaxial_oa_tof import Instrument, coaxial_example
from msdesign.compute.coaxial_oa_tof import arrival_slope, pulse_intervals
from msdesign.components.orthogonal_accelerator import ShieldedAccelerator
from msdesign.components.ion_mirror.gridded import GriddedMirror
from msdesign.components.collector.collector import PlanarCollector
from msdesign.geometry.solids import Cylinder
from msdesign.assemblies.designs.coaxial_oa_tof.housing import FlightTube
from msdesign.geometry.placement import Placement
from msdesign.particles import ParticleRelease
from msdesign.particles.distributions import uniform
from msdesign.particles.sampling import uniforms
from msdesign.physics import ion
from msdesign.physics.quantities import integer, real64
from msdesign.tracing import trace_axial

HISTORICAL = "frozen_3fe1abfe"


def historical():
    """Frozen geometry and drive with the known detector/shield interference."""
    path = Path(__file__).with_name(HISTORICAL+".json")
    case = json.loads(path.read_text(encoding="utf-8-sig"))
    original = case["oa_geometry"]
    g = {key[:-3]: val*1e-3 for key, val in original.items()
         if key.endswith("_mm") and isinstance(val, (float, int))}
    oa = ShieldedAccelerator(
        edges_m=(g["repeller_front_z"], g["grid1_z"], g["intermediate2_z"], g["grid2_z"]),
        center_m=(g["axis_x"], g["axis_y"]), ring_centers_m=tuple(z*1e-3 for z in original["ring_z_mm"]),
        plate_size_m=(g["electrode_width"],)*2, aperture_size_m=(g["bore_width"],)*2,
        ring_thickness_m=g["ring_thickness"], repeller_thickness_m=g["repeller_thickness"],
        shield_gap_m=(g["shield_inner_width"]-g["electrode_width"])/2, shield_thickness_m=g["shield_wall"],
        port_width_m=g["numerical_port_width"], port_height_m=g["numerical_port_height"])
    pulse = case["pulse"]
    start = pulse["time_us"]*1e-6
    pulse_stop_s = start + pulse["width_us"]*1e-6
    groups = case["oa_groups"]
    voltage = {name: entry.get("on_voltage_v", entry.get("voltage_v"))
               for name, entry in groups.items()}
    if voltage.pop("grounded_shield") != 0.:
        raise ValueError("The OA shield requires the local reference potential")

    tof_design = case["tof"]
    t = {name: value*1e-3 for name, value in tof_design["geometry_mm"].items()}
    v = tof_design["electrodes_v"]
    c = tof_design["coordinate_convention"]
    n = tof_design["rings"]
    axis = tuple(value*1e-3 for value in c["reflectron_axis"])
    mirror = GriddedMirror(stages_m=(t["L_stage1"], t["L_stage2"]),
                           bore_radius_m=t["bore_r"], ring_radius_m=t["ring_outer_r"],
                           ring_thickness_m=t["ring_thickness"], ring_counts=(n["stage1_count"], n["stage2_count"]))
    back, cap = t["shield_outer_z_min"], t["shield_endcap_thickness"]
    shield_end_m = t["L_flight"] + mirror.edges_m[-1] + t["ring_thickness"] + t["shield_axial_gap"]
    device = Instrument(oa, mirror, PlanarCollector(Cylinder(t["detector_radius"], t["detector_thickness"])),
                        FlightTube(t["flight_tube_r"], t["flight_tube_wall"], cap, shield_end_m+cap-back), HISTORICAL,
                        Placement(translation_m=(*axis, t["L_flight"])),
                        Placement(translation_m=(c["detector_x"]*1e-3, 0., t["detector_z"])),
                        Placement(translation_m=(*axis, back)))
    off = {k: entry["off_voltage_v"] for k, entry in groups.items() if entry["kind"] == "pulse"}
    return device.bind(
        oa.pulse(voltage, off, start_s=start, stop_s=pulse_stop_s),
        mirror.static_drives((v["entgrid"], v["midgrid"], v["backplate"])))


def demonstration(*, source=None, **parameters):
    """Pair coaxial_example(**parameters) with a world-frame source or a three-particle weighted example population."""
    instrument = coaxial_example(**parameters)
    if source is None:
        oa, oa_placement = instrument.design.accelerator, instrument.design.oa_placement
        repeller_z, first_grid_z = oa.edges_m[:2]
        gap = first_grid_z - repeller_z
        birth_positions = [[0., 0., repeller_z+fraction*gap] for fraction in (.2, .4, .6)]
        source = ParticleRelease(
            species=ion(100., 1), particle_id=[1, 2, 3], weight=[1., 2., 1.],
            time_s=[0., .5e-6, 1e-6], position_m=oa_placement.position(birth_positions),
            velocity_m_s=oa_placement.vector([[235., 0., 0.]]*3),
        )
    return instrument, source


def correlated_cloud(*, count, seed, slope_s_inv, half_spread_m_s):
    """Artificial 2.2 mm packet at extraction, with a known conditional velocity distribution."""
    n, half = integer(count), real64(half_spread_m_s)
    if n <= 0 or half < 0:
        raise ValueError("Positive sample size and nonnegative residual half-width required")
    u = uniforms(_ids(n), 2, seed=seed, sample_group="oa", process="extraction")
    z, noise = uniform(u, [-.0011, -half], [.0011, half]).T
    v = real64(slope_s_inv)*z + noise
    return _packet(z, v, np.ones(n), f"oa_{seed}")


def _ids(n):
    return np.arange(1, n+1, dtype=np.int64) + 2**53


def _packet(z, v, weights, cohort):
    n = len(z)
    p, speed = np.zeros((n, 3)), np.zeros((n, 3))
    p[:, 2], speed[:, 0], speed[:, 2] = .002+z, 235., v
    return ParticleRelease(ion(100, 1), _ids(n), weights, np.full(n, 2e-6), p, speed,
                           cohort=cohort, state_kind="cloud")


def conditioned_cloud(*, order):
    """Integrate the correlated reference packet at fixed first-grid speed."""
    a = 6000.*ion(100, 1).charge_to_mass_c_kg
    length, slope, spread = .0011, 8e4, 100.
    # Split the marginal where a support edge meets a corner or a turning point.
    knots = sorted(x-v*v/(2*a) for x in (-length, length) for v in (0., slope*x-spread, slope*x+spread))
    nodes, weights = np.polynomial.legendre.leggauss(integer(order))
    rows = []
    for lo, hi in zip(knots, knots[1:]):
        # A square substitution resolves the square-root endpoints.
        for u, w in zip((nodes+1)/2, weights):
            xi = hi-(hi-lo)*u*u
            inner, outer = np.sqrt(2*a*np.maximum(0., [-length-xi, length-xi]))
            y = slope*xi + np.array([-spread, spread])
            left, right = 2*y/(1+np.sqrt(1-2*slope*y/a))
            for low, high in ((-outer, -inner), (inner, outer)):
                l, r = max(left, low), min(right, high)
                if l >= r:
                    continue
                weight = w*u*(hi-lo)*(r-l)/(8*length*spread)
                for v in (l+r)/2 + np.array([-1., 1.])*(r-l)/(2*np.sqrt(3)):
                    rows.append((xi, v, weight))
    xi, v, w = np.array(rows).T
    z = xi+v**2/(2*a)
    return _packet(z, v, w, f"oa_quadrature_{order}"), xi


def grid_setting(drift_m, voltage_v):
    """Study grid 2 while holding the other OA potentials fixed."""
    return coaxial_example(drift_m=drift_m, potentials_v=(100., 70., voltage_v, 0.))


def run_case(*, pitch_m=None, stop_s=60e-6, plane=("detector", "incident"), direction=-1, crossing=1,
             delta_z_m=1e-5, tracer=trace_axial, max_memory_bytes=None, **parameters):
    """Run the baseline once. Set delta_z_m=None to skip the four perturbed flights."""
    instrument, source = demonstration(**parameters)
    source.require_population()
    pulse = instrument.extraction_pulse
    inputs = instrument.axial_inputs()
    result = tracer(source, stop_s=stop_s, **inputs)
    result.require_conditions(stop_s=stop_s, **inputs)
    arrival = result.observation.select(plane=plane, direction=direction, crossing=crossing)
    totals = arrival_totals(source, arrival)
    if totals.parents.count != totals.events.count:
        raise ValueError("Spot and time spreads require one crossing per particle")
    print(instrument.design.name)
    birth_tof = arrival.tof_s()
    pulse_tof = event_delays(arrival, origin_s=pulse.start_s)
    for pid, time, age, delay in zip(arrival.particle_id, arrival.time_s, birth_tof, pulse_tof, strict=True):
        print(dict(particle_id=int(pid), pulse_id=1, arrival_time_s=float(time),
                   tof_from_birth_s=float(age), tof_from_pulse_s=float(delay)))
    print("window", totals, "weighted transmission", totals.parent_fraction)
    if totals.parents.weight:
        sigma = moments(np.column_stack((birth_tof, pulse_tof, arrival.position_m)),
                        weights=source.weight[arrival.parent_rows]).sigma
        print("weighted population sigma", dict(from_birth_s=float(sigma[0]),
              from_pulse_s=float(sigma[1]), world_xyz_m=sigma[2:].tolist()))
        print("sample ranges (s)", dict(from_birth=float(np.ptp(birth_tof)),
                                         from_pulse=float(np.ptp(pulse_tof))))
    if (arrival.event_scope()[0].key, direction) == inputs["stop_on"] and crossing == 1:
        intervals = pulse_intervals(result.observation, pulse=pulse)
        if totals.parents.weight:
            budget = error_budget(intervals.duration_s, weights=intervals.weights,
                                  coefficients=np.ones(len(intervals.endpoints)))
            print("pulse to detector, matched intervals", intervals.endpoints, budget)
    print("turning points (ID, time in s, z in m, zone)",
          [(turn.particle_id, turn.state.time_s, turn.state.position_m[2], turn.zone) for turn in result.turns])
    if delta_z_m is not None:
        print("d(arrival time)/d(birth z), fixed birth time and velocity",
              arrival_slope(instrument, source, delta_z_m=delta_z_m, tracer=tracer,
                            stop_s=stop_s, plane=plane, direction=direction, crossing=crossing,
                            base_trace=result))
    projection = None
    if pitch_m is not None:
        from msdesign.adapters.simion.grid import project_grid
        projection = project_grid(instrument.design.layout.electrode_geometry, drives=instrument.drives,
                                  ideal_grids=instrument.design.ideal_grids, required_bores=instrument.design.required_bores,
                                  pitch_m=pitch_m,
                                  max_memory_bytes=max_memory_bytes)
        print("pitch (m), grid, unsupported groups", pitch_m, projection.nodes.shape, projection.unsupported_groups)
    return instrument, source, result, projection


if __name__ == "__main__":
    run_case()
    print("historical conflict", historical().design.layout.containing((.058, 0., -.0005)))
