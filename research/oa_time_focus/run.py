"""Run an idealized continuous experiment, or project the named mechanical examples."""

from functools import partial
from pathlib import Path
import json

import numpy as np
from msdesign.analysis.beam import arrival_totals
from msdesign.analysis.population import moments
from msdesign.analysis.search import local_search
from msdesign.analysis.selection import Assessment, select
from msdesign.analysis.uncertainty import error_budget
from msdesign.assemblies.designs.coaxial_oa_tof.instrument import pulse_intervals
from msdesign.assemblies.designs.coaxial_oa_tof import Instrument, coaxial_example
from msdesign.compute.coaxial_oa_tof import arrival_slope
from msdesign.components.orthogonal_accelerator import axial_accelerator
from msdesign.components.ion_mirror.gridded import GriddedMirror
from msdesign.components.detector.collector import PlanarDetector
from msdesign.geometry.solids import Cylinder
from msdesign.assemblies.designs.coaxial_oa_tof.housing import FlightTube
from msdesign.geometry.placement import Placement
from msdesign.components.orthogonal_accelerator.geometry import shielded_plates
from msdesign.compute.iteration import iterate
from msdesign.compute.scan import scan
from msdesign.fields.drive import PulseDrive
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.quantities import real64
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
    end = start + pulse["width_us"]*1e-6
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
    end = t["L_flight"] + mirror.edges_m[-1] + t["ring_thickness"] + t["shield_axial_gap"]
    device = Instrument(oa, mirror, PlanarDetector(Cylinder(t["detector_radius"], t["detector_thickness"])),
                        FlightTube(t["flight_tube_r"], t["flight_tube_wall"], cap, end+cap-back), HISTORICAL,
                        Placement(translation_m=(*axis, t["L_flight"])),
                        Placement(translation_m=(c["detector_x"]*1e-3, 0., t["detector_z"])),
                        Placement(translation_m=(*axis, back)))
    off = {k: entry["off_voltage_v"] for k, entry in groups.items() if entry["kind"] == "pulse"}
    return device.bind(
        oa.pulse(voltage, off, start_s=start, stop_s=end),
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


def focus_scan(source, *, drifts_m, start_v, bounds_v, step_v, resolution_v, limit, stop_s):
    """Retune grid 2 per drift length. Compare common-pulse ranges only on complete single turns."""
    source.require_population()
    suggest = partial(local_search, start=(start_v,), bounds=(bounds_v,), steps=(step_v,),
                      resolution=(resolution_v,), direction="min")

    def tune(drift_m, *, fresh):
        def measure(point):
            instrument = coaxial_example(drift_m=drift_m, potentials_v=(100., 70., point[0], 0.))
            flight = instrument.trace(source, tracer=trace_axial, stop_s=stop_s)
            arrivals = flight.observation.select(plane=("detector", "incident"), direction=-1, crossing=1)
            totals = arrival_totals(source, arrivals)
            if totals.parents.count != totals.population.count:
                return Assessment("incomplete", reason="missing arrivals in the observation window")
            if sorted(t.particle_id for t in flight.turns) != sorted(source.particle_id):
                return Assessment("unverified", reason="different reflection branch")
            return Assessment("measured", (np.ptp(arrivals.time_s),))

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


def run_case(*, pitch_m=None, stop_s=60e-6, plane=("detector", "incident"), direction=-1, crossing=1,
             delta_z_m=1e-5, tracer=trace_axial, max_memory_bytes=None, **parameters):
    """Run the baseline once. Set delta_z_m=None to skip the four perturbed flights."""
    instrument, source = demonstration(**parameters)
    source.require_population()
    pulse = instrument.drives.channels["oa", "repeller"]
    if type(pulse) is not PulseDrive or pulse.count != 1:
        raise ValueError("Pulse timing requires a unique extraction pulse")
    result = instrument.trace(source, tracer=tracer, stop_s=stop_s)
    arrival = result.observation.select(plane=plane, direction=direction, crossing=crossing)
    totals = arrival_totals(source, arrival)
    if totals.parents.count != totals.events.count:
        raise ValueError("Spot and time spreads require one crossing per particle")
    print(instrument.design.name)
    birth_tof = arrival.tof_s()
    pulse_tof = arrival.time_s - pulse.start_s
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
        intervals = pulse_intervals(result.observation, pulse_start_s=pulse.start_s)
        if totals.parents.weight:
            budget = error_budget(intervals.duration_s, weights=intervals.weights, coefficients=[1]*4)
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
