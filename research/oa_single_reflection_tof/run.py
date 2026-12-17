"""Run an idealized continuous experiment, or project the named mechanical examples."""

from pathlib import Path
import json

import numpy as np
from msdesign.tracing.axial_exact import trace_axial

from msdesign.analysis.beam import transmission
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import assemble, arrival_slope, coaxial_example
from msdesign.components.orthogonal_accelerator import three_zone
from msdesign.components.single_reflection_tof import Reflectron
from msdesign.fields.drive import PulseDrive
from msdesign.geometry.electrodes import Electrode
from msdesign.particles import ParticleRelease
from msdesign.physics import ion

HISTORICAL = "frozen_3fe1abfe"


def historical():
    """Frozen geometry and drive with the known detector/shield interference."""
    path = Path(__file__).with_name(HISTORICAL+".json")
    case = json.loads(path.read_text(encoding="utf-8-sig"))
    original = case["oa_geometry"]
    g = {key[:-3]: val*1e-3 for key, val in original.items()
         if key.endswith("_mm") and isinstance(val, (float, int))}
    center = (g["axis_x"], g["axis_y"])
    ground = "grounded_shield"
    wall = g["shield_wall"]
    rear = g["shield_back_z"]
    end = g["shield_center_z"] + g["shield_span_z"]/2
    port = ((g["negative_x_face"]+wall/2, g["port_center_y"], g["port_center_z"]),
            (wall, g["numerical_port_width"], g["numerical_port_height"]))
    outer = (g["shield_outer_width"]/2,)*2
    inner = (g["shield_inner_width"]/2,)*2
    repeller = g["repeller_front_z"]
    solids = [Electrode("shield_wall", ground, rear+wall, end, outer, center, inner, (port,)),
              Electrode("shield_rear_cap", ground, rear, rear+wall, outer, center),
              Electrode("repeller", "repeller", repeller-g["repeller_thickness"], repeller,
                        (g["electrode_width"]/2,)*2, center)]
    for i, z_mm in enumerate(original["ring_z_mm"], 1):
        name = f"ring_{i:04d}"
        z, half = z_mm*1e-3, g["ring_thickness"]/2
        solids.append(Electrode(name, name, z-half, z+half, (g["electrode_width"]/2,)*2,
                               center, (g["bore_width"]/2,)*2))
    pulse = case["pulse"]
    start = pulse["time_us"]*1e-6
    end = start + pulse["width_us"]*1e-6
    groups = case["oa_groups"]
    voltage = {name: entry.get("on_voltage_v", entry.get("voltage_v"))
               for name, entry in groups.items()}
    oa = three_zone(edges_m=(repeller, g["grid1_z"], g["intermediate2_z"], g["grid2_z"]),
                    potentials_v=tuple(voltage[name] for name in
                                       ("repeller", "intermediate_grid_1", "intermediate_grid_2", "exit_grid")),
                    electrodes=solids, other_potentials_v=voltage,
                    center_m=center, half_width_m=g["bore_width"]/2)

    tof_design = case["tof"]
    t = {name: value*1e-3 for name, value in tof_design["geometry_mm"].items()}
    v = tof_design["electrodes_v"]
    c = tof_design["coordinate_convention"]
    n = tof_design["rings"]
    tof = Reflectron(drift_m=t["L_flight"], stages_m=(t["L_stage1"], t["L_stage2"]),
                     endpoint_voltages_v=(v["entgrid"], v["midgrid"], v["backplate"]),
                     center_m=tuple(value*1e-3 for value in c["reflectron_axis"]),
                     bore_radius_m=t["bore_r"], ring_radius_m=t["ring_outer_r"],
                     ring_thickness_m=t["ring_thickness"], ring_counts=(n["stage1_count"], n["stage2_count"]),
                     shield_radius_m=t["flight_tube_r"], shield_wall_m=t["flight_tube_wall"],
                     shield_back_z_m=t["shield_outer_z_min"], shield_cap_m=t["shield_endcap_thickness"],
                     shield_gap_m=t["shield_axial_gap"], detector_z_m=t["detector_z"],
                     detector_center_m=(c["detector_x"]*1e-3, 0.),
                     detector_radius_m=t["detector_radius"], detector_thickness_m=t["detector_thickness"])
    return assemble(oa, tof, name=HISTORICAL, drives={
        name: PulseDrive(entry["on_voltage_v"]-entry["off_voltage_v"], start, end, entry["off_voltage_v"])
        for name, entry in groups.items() if entry["kind"] == "pulse"})


def demonstration(*, source=None, **parameters):
    """Pair coaxial_example(**parameters) with a world-frame source or three reference particles."""
    instrument = coaxial_example(**parameters)
    if source is None:
        front = instrument.layout.instances[0]
        oa, oa_placement = front.component, front.placement
        repeller_z, first_grid_z = oa.field.edges_m[:2]
        gap = first_grid_z - repeller_z
        birth_positions = [[0., 0., repeller_z+fraction*gap] for fraction in (.2, .4, .6)]
        source = ParticleRelease(
            species=ion(100., 1), particle_id=[1, 2, 3], weight=[1., 2., 1.],
            time_s=[0., .5e-6, 1e-6], position_m=oa_placement.position(birth_positions),
            velocity_m_s=oa_placement.vector([[235., 0., 0.]]*3),
        )
    return instrument, source


def run_case(*, pitch_m=None, stop_s=60e-6, plane=("tof", "detector"), direction=-1, crossing=1,
             delta_z_m=1e-5, max_memory_bytes=None, **parameters):
    """Run the baseline once. Set delta_z_m=None to skip the four perturbed flights."""
    instrument, source = demonstration(**parameters)
    result = instrument.trace(source, tracer=trace_axial, stop_s=stop_s)
    arrival = result.observation.select(plane=plane, direction=direction, crossing=crossing)
    print(instrument.name)
    pulse = instrument.drives["repeller"]
    birth_tof = arrival.tof_s()
    pulse_tof = arrival.time_s - pulse.start_s
    for pid, time, age, delay in zip(arrival.particle_id, arrival.time_s, birth_tof, pulse_tof, strict=True):
        print(dict(particle_id=int(pid), pulse_id=1, arrival_time_s=float(time),
                   tof_from_birth_s=float(age), tof_from_pulse_s=float(delay)))
    if len(pulse_tof):
        print("sample ranges (s)", dict(from_birth=float(np.ptp(birth_tof)),
                                         from_pulse=float(np.ptp(pulse_tof))))
    print("observed weight / release weight", transmission(source, arrival))
    for event_plane, event_direction in ((("oa", "exit_grid"), 1), (("tof", "mirror_entrance"), 1),
                                         (("tof", "mirror_entrance"), -1), (("tof", "detector"), -1)):
        events = result.observation.select(plane=event_plane, direction=event_direction, crossing=1)
        print(event_plane, event_direction, list(zip(events.particle_id.tolist(), events.time_s.tolist(), strict=True)))
    print("turning points (ID, time in s, z in m, zone)",
          [(pid, float(t), float(p[2]), zone) for pid, t, p, zone in result.turns])
    if delta_z_m is not None:
        print("d(arrival time)/d(birth z), fixed birth time and velocity",
              arrival_slope(instrument, source, delta_z_m=delta_z_m, tracer=trace_axial,
                            stop_s=stop_s, plane=plane, direction=direction, crossing=crossing,
                            base_trace=result))
    projection = None
    if pitch_m is not None:
        from msdesign.adapters.simion.single_reflection import project_sr
        projection = project_sr(instrument, pitch_m=pitch_m, max_memory_bytes=max_memory_bytes)
        print("pitch (m), grid, unsupported groups", pitch_m, projection.nodes.shape, projection.unsupported_groups)
    return instrument, source, result, projection


if __name__ == "__main__":
    run_case()
    print("historical conflict", historical().layout.containing((.058, 0., -.0005)))
