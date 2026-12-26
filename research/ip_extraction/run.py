"""Replay the IP electrical and statistical contracts from a read-only legacy checkout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from msdesign.analysis.statistics import moments
from msdesign.components.ion_processor import Extraction, dual_pressure
from msdesign.components.ion_processor.source import thermal_cloud
from msdesign.components.multipole import round_rods
from msdesign.fields.drive import RFDrive
from msdesign.particles import ParticleRelease
from msdesign.particles.sampling import sequence, uniforms
from msdesign.particles.streams import particle_rng
from msdesign.physics.kinematics import kinetic_energy_j, speed_m_s
from msdesign.physics.gas import Gas
from msdesign.physics.collisions.rates import Channel, collision_rate
from msdesign.physics import Species
from msdesign.physics import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C, ion
from msdesign.physics.quantities import integer, real64
from msdesign.store.legacy import find_references


REFERENCE = "20261016_121423__sim__simion__ion-processor-thermal-n100-auto"
REFERENCE_SUMMARY_SHA256 = "64ae5fa03a1865c761392c6455190bf22ff05282827e49c62c60df2731839049"
SAMPLE_GROUP = "ip-extraction"


def historical_extraction(baseline, point):
    """Decode legacy microseconds and single-electrode peak-to-peak voltages exactly once."""
    electric, clock, schedule = (baseline[k] for k in ("electric", "clock", "schedule"))
    if electric["rf_quench_alignment"] != "requested_time" or point.get("schema_version") != 1:
        raise ValueError("Unknown historical IP point or quench convention")
    epoch = real64(clock["epoch_us"]) / 1e6
    rf = RFDrive.from_peak_to_peak(electric["rf_peak_to_peak_v"], electric["rf_frequency_hz"],
                                    measurement="single", phase_rad=clock["rf_phase_rad"],
                                    time_zero_s=epoch, waveform="cosine")
    times = {key + "_s": epoch + real64(schedule[key + "_us"])/1e6
             for key in ("capture_end", "transfer_end", "lift_end")}
    g, n = baseline["geometry"], baseline["native_geometry"]
    rods = round_rods(g["guide_order"], g["guide_r0_mm"]/1000, n["guide_rod_radius_mm"]/1000,
                      0., (g["guide_length_mm"]-n["guide_rod_end_gap_mm"])/1000)
    guide_rf = rf.with_amplitude_v(real64(electric["guide_rf_peak_to_peak_v"])/2)
    guide = rods.group_drives("guide", guide_rf, common_v=point["guide_offset_v"])
    ip = Extraction(rf=rf, delay_cycles=electric["rf_quench_delay_cycles"], **times,
                    **{k: v for k, v in point.items() if k not in ("schema_version", "guide_offset_v")})
    return guide, ip


def historical_source(source_config):
    geometry, sampling = (source_config[key] for key in ("geometry", "sampling"))
    energy = sampling["axial_kinetic_energy"]
    if (geometry["shape"], geometry["axis"], sampling["strategy"], energy["distribution"]) != (
            "cylinder", "x", "center_first_halton_cylinder_thermal_transverse_v1", "positive_truncated_gaussian"):
        raise ValueError("Expected the historical IP thermal cylinder along x")
    species = ion(source_config["species"]["mass_amu"], source_config["species"]["charge_state"])
    count = integer(source_config["mother_particle_count"])
    if count < 1:
        raise ValueError("Expected one designated central particle")
    center = np.asarray(geometry["center_mm"], dtype=np.float64) / 1000
    mean = energy["mean_ev"] * ELEMENTARY_CHARGE_C
    time_s = source_config["common_time_of_birth_s"]
    cloud = thermal_cloud(species, range(2, count+1), sequence(range(1, count), 6, method="halton"),
                          center_m=center, radius_m=geometry["radius_mm"]/1000,
                          length_m=geometry["height_mm"]/1000, mean_energy_j=mean,
                          sigma_energy_j=energy["sigma_ev"]*ELEMENTARY_CHARGE_C,
                          transverse_k=sampling["transverse_temperature_k"], time_s=time_s)
    # This historic denominator includes a prescribed first row. New population samples do not.
    return ParticleRelease(species, range(1, count+1), np.ones(count), np.full(count, time_s),
                           np.vstack((center, cloud.position_m)),
                           np.vstack(([speed_m_s(species, mean), 0., 0.], cloud.velocity_m_s)),
                           cohort="ip-thermal-cylinder", state_kind="cloud")


def read_inputs(root):
    platform = root / "src/msplatform"
    config = platform / "components/ion_processor/config"
    paths = [config / f"{name}.json" for name in
             ("baseline", "native_operating_point", "source", "acceptance", "gas_environment")]
    paths.append(platform / "physics/data/hs1_example_assumption.json")
    documents, digests = {}, {}
    for path in paths:
        raw = path.read_bytes()
        documents[path.stem] = json.loads(raw)
        digests[path.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
    return documents, digests


def replay(root, catalog, *, source_count=None, rf_frequency_hz=None,
           rf_peak_to_peak_v=None, primary_s=None, rng_seed=524, sample_group=SAMPLE_GROUP):
    """Compute an offline condition using defaults from legacy configuration."""
    inputs, digests = read_inputs(root)
    archived_summary = Path("docs/history/projects/dual_pressure_rectilinear_ion_processor"
                            "/20261016__thermal-source-gui-accepted/PROJECT.txt")
    archived_raw = (root / archived_summary).read_bytes()
    summary_digest = hashlib.sha256(archived_raw).hexdigest()
    digests[archived_summary.as_posix()] = summary_digest
    baseline, point = inputs["baseline"], inputs["native_operating_point"]
    source_config = inputs["source"]
    if source_count is not None:
        source_count = integer(source_count)
        if source_count < 1:
            raise ValueError("Population size must be a positive integer")
        source_config = source_config | {"mother_particle_count": source_count}
    electric = baseline["electric"].copy()
    if rf_frequency_hz is not None:
        electric["rf_frequency_hz"] = real64(rf_frequency_hz)
    if rf_peak_to_peak_v is not None:
        electric["rf_peak_to_peak_v"] = real64(rf_peak_to_peak_v)
    baseline = baseline | {"electric": electric}
    source = historical_source(source_config)
    species, parent = source.species, source.particle_id
    time = source_config["common_time_of_birth_s"]
    if primary_s is None:
        primary_s = (baseline["clock"]["epoch_us"] + baseline["schedule"]["extraction_start_us"]) / 1e6
    else:
        primary_s = real64(primary_s)
    guide, conditions = historical_extraction(baseline, point)
    active, pulse = conditions.resolve("ip", quench_s=primary_s)
    control, _ = conditions.resolve("ip", quench_s=None)

    def row(table, t):
        # The archived vector starts with the independent, continuously driven guide.
        poles = guide.voltages_v(t)
        values = table.voltages_v(t)
        return [poles["guide", "even"], poles["guide", "odd"],
                *(values["ip", f"E{i:02}"] for i in range(3, 16))]

    waveforms = dict(initial=row(active, time), primary=row(active, primary_s), pulse=row(active, pulse),
                     no_quench_at_pulse=row(control, pulse),
                     no_quench_half_cycle=row(control, time + .5/electric["rf_frequency_hz"]))

    def batch(particle_ids):
        return uniforms(particle_ids, 4, seed=rng_seed, sample_group=sample_group,
                        process="offline_collision_draw_check")

    whole = batch(parent)
    first, missing, last = parent[:17], parent[17:49], parent[49:]
    parts = last[::-1], first[::-1], missing[::-1]
    restored_rows = source.rows_for(np.concatenate(parts), coverage="complete")
    recovered = np.empty_like(whole)
    recovered[restored_rows] = np.concatenate([batch(part) for part in parts])
    if not np.array_equal(recovered, whole):
        raise RuntimeError("Random stream depends on scheduling")

    gas = inputs["gas_environment"]
    geometry = baseline["geometry"]
    hp_start = geometry["guide_length_mm"] / 1000
    hp_end = hp_start + geometry["hp_length_mm"] / 1000
    radius = geometry["r0_mm"] / 1000
    native = baseline["native_geometry"]
    xmin = native["domain_start_x_mm"] / 1000
    xmax = hp_end + (geometry["lp_length_mm"] + native["domain_end_x_margin_mm"]) / 1000
    z_extent = native["domain_halfwidth_z_mm"] / 1000
    query_min = [xmin, native["domain_min_y_mm"] / 1000, -z_extent]
    query_max = [xmax, native["domain_max_y_mm"] / 1000, z_extent]
    test_points = [[hp_start - 1e-6, 0, 0], [hp_start, 0, 0], [hp_end, 0, 0],
                   [hp_end, 0, radius], [xmax + 1e-6, 0, 0]]
    cross_section = float(inputs["hs1_example_assumption"]["cross_section_m2"])
    pressure = {row["region_id"]: row["pressure_pa"] for row in gas["regions"]}
    temperature = gas["temperature_k"]
    # Freeze one stationary neutral velocity to isolate the hard-sphere
    # relative-speed and free-flight units using the reference source speed.
    # This conditional calculation does not integrate a thermal HS1 trajectory.
    relative_speed = float(np.linalg.norm(source.velocity_m_s[0]))
    nitrogen = Species("N2", 28*ATOMIC_MASS_KG, 0.)
    bath = {label: Gas.ideal(nitrogen, p, temperature) for label, p in pressure.items()}
    environment = dual_pressure(high=(bath["hp"],), low=(bath["lp"],), edges_m=(hp_start, hp_end, xmax),
                                half_widths_m=(radius, radius), query_min_m=query_min, query_max_m=query_max)
    masks = [s.zone.split(".")[-1] if s.zone else "vacuum" if s.vacuum else "unavailable"
             for s in (environment.sample(p, 0) for p in test_points)]
    if masks != ["vacuum", "hp", "lp", "vacuum", "unavailable"]:
        raise RuntimeError("HP/LP boundary counterexample failed")
    model = Channel("uncalibrated-hs1-example", species, nitrogen, "elastic", cross_section)
    rate = {label: collision_rate(model, Gas(nitrogen, g.density_m3, 0), source.velocity_m_s[0])
            for label, g in bath.items()}
    uniform = particle_rng(rng_seed, 1, "fixed_relative_speed_free_flight",
                           sample_group=sample_group).random(10000)
    unit_depth = -np.log1p(-uniform)
    source_energy = kinetic_energy_j(species, source.velocity_m_s)
    history = None
    if summary_digest == REFERENCE_SUMMARY_SHA256:
        history = {
            "source": archived_summary.as_posix(),
            "summary_sha256": summary_digest,
            "reported_counts": {"source": 100, "captured": 97, "extracted": 97},
            "reported_solver_stop_ids": [24, 64, 80],
            "reported_hp_mean_energy_j": 0.0427678775 * ELEMENTARY_CHARGE_C,
            "reported_pre_extraction_axial_sigma_m": 0.326289823e-3,
            "reported_extraction_mean_energy_j": 3892.109885 * ELEMENTARY_CHARGE_C,
            "reported_arrival_sigma_s": 3.179094190e-9,
        }
    return {
        "reference": REFERENCE, "catalog_matches": find_references(catalog, REFERENCE), "input_sha256": digests,
        "source_count": len(parent), "mass_kg": species.mass_kg, "charge_c": species.charge_c,
        "frequency_hz": electric["rf_frequency_hz"], "primary_s": primary_s, "pulse_s": pulse,
        "rf_voltage_v": {
            "single_electrode_peak": electric["rf_peak_to_peak_v"] / 2,
            "single_electrode_peak_to_peak": electric["rf_peak_to_peak_v"],
            "differential_peak_to_peak": 2 * electric["rf_peak_to_peak_v"],
        },
        "rng_seed": rng_seed, "sample_group": sample_group,
        "waveforms_v": waveforms, "gas_boundary_labels": masks,
        "source_mean_energy_j": float(moments(source_energy, weights=source.weight).mean[0]),
        "fixed_relative_speed_sampling": {
            "relative_speed_m_s": relative_speed, "rate_per_s": rate,
            "samples": len(uniform), "mean_unit_optical_depth": float(unit_depth.mean()),
        },
        "prescribed_bath": {
            "temperature_k": temperature, "pressure_pa": pressure,
            "gas_mass_kg": nitrogen.mass_kg,
            "stationary_ion_rate_per_s": {k: collision_rate(model, g, (0, 0, 0)) for k, g in bath.items()},
            "uncalibrated_cross_section_m2": cross_section,
        },
        "rng_record_count": len(recovered), "rng_recovered_count": len(missing),
        "historical_summary": history,
        "functional_checks": None,
        "measurement": "offline source, waveforms and prescribed-gas sampling",
        "qualification_pending": ["raw event and terminal replay", "HS1 tracking"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_checkout", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--sample-group", default=SAMPLE_GROUP)
    options = parser.parse_args()
    print(json.dumps(replay(options.old_checkout, options.catalog, sample_group=options.sample_group), indent=2))
