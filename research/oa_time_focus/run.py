"""Run an idealized continuous experiment, or project the named mechanical examples."""

from functools import partial
from pathlib import Path
import json

import numpy as np
from msdesign.analysis.beam.passage import arrival_totals, event_delays
from msdesign.analysis.detection.incidents import Incidents
from msdesign.analysis.statistics import moments
from msdesign.analysis.search import local_search
from msdesign.analysis.selection import Assessment, select
from msdesign.analysis.uncertainty import error_budget
from msdesign.assemblies.designs.coaxial_oa_tof import Instrument, coaxial_example
from msdesign.compute.coaxial_oa_tof import arrival_slope
from msdesign.components.orthogonal_accelerator import axial_accelerator
from msdesign.components.ion_mirror.gridded import GriddedMirror
from msdesign.components.collector.collector import PlanarCollector
from msdesign.geometry.solids import Cylinder
from msdesign.assemblies.designs.coaxial_oa_tof.housing import FlightTube
from msdesign.geometry.placement import Placement
from msdesign.components.orthogonal_accelerator.geometry import shielded_plates
from msdesign.compute.iteration import iterate
from msdesign.compute.scan import scan
from msdesign.particles import ParticleRelease
from msdesign.particles.distributions import uniform
from msdesign.particles.release import named_groups
from msdesign.particles.sampling import uniforms
from msdesign.physics import ion
from msdesign.physics.quantities import integer, real64, vector
from msdesign.tracing import trace_axial

HISTORICAL = "frozen_3fe1abfe"


def historical():
    """Frozen geometry and drive with the known detector/shield interference."""
    path = Path(__file__).with_name(HISTORICAL+".json")
    case = json.loads(path.read_text(encoding="utf-8-sig"))
    original = case["oa_geometry"]
    g = {key[:-3]: val*1e-3 for key, val in original.items()
         if key.endswith("_mm") and isinstance(val, (float, int))}
    center = (g["axis_x"], g["axis_y"])
    solids, passages = shielded_plates(g, (value*1e-3 for value in original["ring_z_mm"]))
    repeller = g["repeller_front_z"]
    pulse = case["pulse"]
    start = pulse["time_us"]*1e-6
    pulse_stop_s = start + pulse["width_us"]*1e-6
    groups = case["oa_groups"]
    voltage = {name: entry.get("on_voltage_v", entry.get("voltage_v"))
               for name, entry in groups.items()}
    oa = axial_accelerator(edges_m=(repeller, g["grid1_z"], g["intermediate2_z"], g["grid2_z"]),
                    electrodes=solids, required_bores=passages,
                    center_m=center, half_width_m=g["bore_width"]/2)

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


def focus_scan(source, *, drifts_m, start_v, bounds_v, step_v, resolution_v, limit, stop_s):
    """Retune grid 2 per drift length. Compare common-pulse ranges only on complete single mirror visits."""
    source.require_population()
    suggest = partial(local_search, start=(start_v,), bounds=(bounds_v,), steps=(step_v,),
                      resolution=(resolution_v,), direction="min")

    def tune(drift_m, *, fresh):
        def measure(point):
            instrument = coaxial_example(drift_m=drift_m, potentials_v=(100., 70., point[0], 0.))
            flight = trace_axial(source, stop_s=stop_s, **instrument.axial_inputs())
            arrivals = Incidents(observation=flight.observation, plane=("detector", "incident"), crossing=1)
            source.require_same_births(arrivals.source)
            totals = arrivals.totals
            if totals.parents.count != totals.population.count:
                return Assessment("incomplete", reason="missing arrivals in the observation window")
            delays = instrument.extraction_intervals(flight).duration_s.sum(axis=1)
            return Assessment("measured", (np.ptp(delays),))

        return iterate(suggest, use="rank", limit=limit, measure=measure)

    rows = tuple(scan(map(real64, drifts_m), tune))
    best = []
    for row in rows:
        inner = row.result
        if inner.reason != "resolution_reached":
            best.append(Assessment("incomplete", reason=inner.reason))
        else:
            best.append(min(inner.measurements.values(), key=lambda a: a.values))
    return rows, select(best, mode="single", directions=("min",))


def operating_scan(sources, *, candidates, stop_s, minimum_transmission, max_tube_m, tracer=trace_axial):
    """One design and voltage for every cohort. Rank worst window transmission and time sigma."""
    groups = named_groups(sources)
    minimum, length = real64(minimum_transmission), real64(max_tube_m)
    if not groups or not 0 <= minimum <= 1 or length <= 0:
        raise ValueError("Specify populations, a minimum fraction and a positive length limit")

    def measure(point, *, fresh):
        drift, voltage = point
        instrument = coaxial_example(drift_m=drift, potentials_v=(100., 70., voltage, 0.))
        if instrument.design.tube.length_m > length:
            return Assessment("invalid_design", reason="tube length exceeds limit"), ()
        records, sigmas, fractions, requirements = [], [], [], []
        for source in groups.values():
            source.require_population()
            flight = tracer(source, stop_s=stop_s, **instrument.axial_inputs())
            arrival = Incidents(observation=flight.observation, plane=("detector", "incident"),
                                crossing=1, gate_s=(float(min(source.time_s)), stop_s), end_on=("domain_exit",))
            source.require_same_births(arrival.source)
            outcomes = arrival.outcomes
            totals = outcomes.totals()
            if totals.bounds is None:
                raise ValueError("Each population requires positive total weight")
            intervals = instrument.extraction_intervals(flight)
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


def run_case(*, pitch_m=None, stop_s=60e-6, plane=("detector", "incident"), direction=-1, crossing=1,
             delta_z_m=1e-5, tracer=trace_axial, max_memory_bytes=None, **parameters):
    """Run the baseline once. Set delta_z_m=None to skip the four perturbed flights."""
    instrument, source = demonstration(**parameters)
    source.require_population()
    pulse = instrument.extraction_pulse
    result = tracer(source, stop_s=stop_s, **instrument.axial_inputs())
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
    if arrival.event_scope()[0].key == ("detector", "incident") and (direction, crossing) == (-1, 1):
        intervals = instrument.extraction_intervals(result)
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
