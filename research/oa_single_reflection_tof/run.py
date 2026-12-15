"""Run an idealized continuous experiment, or project the named mechanical examples."""

from pathlib import Path
import json

import numpy as np
from msdesign.tracing.axial_exact import trace_axial

from msdesign.analysis.beam import transmission
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import assemble, arrival_slope
from msdesign.components.orthogonal_accelerator import three_zone
from msdesign.components.single_reflection_tof import reflectron
from msdesign.fields.drive import PulseDrive
from msdesign.geometry.electrodes import Electrode
from msdesign.particles import particle_release
from msdesign.physics import ion

HISTORICAL = "frozen_3fe1abfe"
DEMONSTRATION = "coaxial_software_demonstration_v1"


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
    tof = reflectron(drift_m=t["L_flight"], stages_m=(t["L_stage1"], t["L_stage2"]),
                     potentials_v=(v["entgrid"], v["midgrid"], v["backplate"]),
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


def demonstration():
    """Small coaxial ideal-field example with a separate offset detector."""
    oa = three_zone(
        edges_m=(0., .005, .01, .02), potentials_v=(100., 70., 30., 0.),
        electrodes=(Electrode("repeller", "repeller", -.001, 0., (.006, .006)),
                    Electrode("ring1", "intermediate_grid_1", .005, .0055, (.006, .006),
                              inner=(.004, .004))),
        half_width_m=.004)
    tof = reflectron(
        entrance_z_m=.02, drift_m=.1, stages_m=(.1,), potentials_v=(0., 200.),
        bore_radius_m=.015, ring_radius_m=.02, ring_thickness_m=.001, ring_counts=(3,),
        shield_radius_m=.03, shield_wall_m=.002, shield_back_z_m=-.005,
        shield_cap_m=.001, shield_gap_m=.01, detector_center_m=(.010, 0.),
        detector_radius_m=.004, detector_thickness_m=.001)
    instrument = assemble(oa, tof, name=DEMONSTRATION, drives={
        name: PulseDrive(voltage, 2e-6, 12e-6) for name, voltage in oa.potentials_v.items()})
    source = particle_release(species=ion(100., 1), particle_id=[1, 2, 3], weight=[1., 2., 1.],
                              time_s=[0., .5e-6, 1e-6], position_m=[[0., 0., z] for z in (.001,.002,.003)],
                              velocity_m_s=[[235., 0., 0.]]*3)
    return instrument, source


def main():
    instrument, source = demonstration()
    result = instrument.trace(source, tracer=trace_axial, stop_s=60e-6)
    arrival = result.observation.select(plane=("tof", "detector"), direction=-1, crossing=1)
    print(instrument.name)
    print("arrival IDs", arrival.particle_id.tolist(), "TOF (s)", arrival.tof_s(source).tolist())
    print("observed weight / release weight", transmission(source, arrival))
    for plane, direction in ((("oa", "exit_grid"), 1), (("tof", "mirror_entrance"), 1),
                             (("tof", "mirror_entrance"), -1), (("tof", "detector"), -1)):
        events = result.observation.select(plane=plane, direction=direction, crossing=1)
        print(plane, direction, dict(zip(events.particle_id.tolist(), events.time_s.tolist())))
    print("turning points (ID, time in s, z in m, zone)",
          [(pid, float(t), float(p[2]), zone) for pid, t, p, zone in result.turns])
    print("d(arrival time)/d(birth z), fixed birth time and velocity",
          arrival_slope(instrument, source, delta=1e-5, tracer=trace_axial, stop_s=60e-6))
    print("historical conflict", historical().containing((.058, 0., -.0005)))


if __name__ == "__main__":
    main()
