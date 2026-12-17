"""Replay the IP electrical and statistical contracts from a read-only legacy checkout."""

import argparse
from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import NormalDist

import numpy as np

from msdesign.analysis.population import moments
from msdesign.components.ion_processor import electrode_drives, region
from msdesign.particles import ParticleRelease, particle_rng, particle_rngs
from msdesign.physics import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C, ion
from msdesign.physics.quantities import integer, real64


REFERENCE = "20261016_121423__sim__simion__ion-processor-thermal-n100-auto"
REFERENCE_SUMMARY_SHA256 = "64ae5fa03a1865c761392c6455190bf22ff05282827e49c62c60df2731839049"
BOLTZMANN_J_K = 1.380649e-23
SAMPLE_GROUP = "ip-extraction"


def radical_inverse(index, base):
    value, factor = 0.0, 1.0 / base
    while index:
        index, digit = divmod(index, base)
        value += digit * factor
        factor /= base
    return value


def historical_source(source_config):
    geometry, sampling = (source_config[key] for key in ("geometry", "sampling"))
    energy = sampling["axial_kinetic_energy"]
    if (geometry["shape"], geometry["axis"], sampling["strategy"], energy["distribution"]) != (
            "cylinder", "x", "center_first_halton_cylinder_thermal_transverse_v1", "positive_truncated_gaussian"):
        raise ValueError("该研究仅复算旧 IP 的 x 轴热圆柱母群")
    species = ion(source_config["species"]["mass_amu"], source_config["species"]["charge_state"])
    count = source_config["mother_particle_count"]
    center = np.asarray(geometry["center_mm"], dtype=np.float64) / 1000
    pos = np.broadcast_to(center, (count, 3)).copy()
    vel = np.zeros_like(pos)
    normal = NormalDist()
    mean_j, sigma_j = (energy[key] * ELEMENTARY_CHARGE_C for key in ("mean_ev", "sigma_ev"))
    lower = normal.cdf(-mean_j / sigma_j)
    thermal = np.sqrt(BOLTZMANN_J_K * sampling["transverse_temperature_k"] / species.mass_kg)
    vel[0, 0] = np.sqrt(2 * mean_j / species.mass_kg)
    for i in range(1, count):
        radius = geometry["radius_mm"] / 1000 * np.sqrt(radical_inverse(i, 2))
        angle = 2 * np.pi * radical_inverse(i, 3)
        pos[i] += [(radical_inverse(i, 5) - 0.5) * geometry["height_mm"] / 1000,
                   radius * np.cos(angle), radius * np.sin(angle)]
        draw = normal.inv_cdf(lower + (1 - lower) * radical_inverse(i, 7))
        vel[i, 0] = np.sqrt(2 * (mean_j + sigma_j * draw) / species.mass_kg)
        vel[i, 1:] = [thermal * normal.inv_cdf(radical_inverse(i, base)) for base in (11, 13)]
    return ParticleRelease(species, np.arange(1, count + 1, dtype=np.int64), np.ones(count),
                           np.full(count, source_config["common_time_of_birth_s"]), pos, vel,
                           cohort="ip-thermal-cylinder")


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


def locate_reference(catalog):
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {
            table: db.execute(f"SELECT id, path FROM {table} WHERE id LIKE ? OR path LIKE ?",
                              (f"%{REFERENCE}%",) * 2).fetchall()
            for table in ("runs", "assets", "run_execution")
        }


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
            raise ValueError("母群大小须为正整数")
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
    active, pulse = electrode_drives(baseline, point, instance="ip", quench_s=primary_s)
    control, _ = electrode_drives(baseline, point, instance="ip", quench_s=None)

    def row(table, t):
        values = table.voltages_v(t)
        return [values["ip", f"E{i:02}"] for i in range(1, 16)]

    waveforms = dict(initial=row(active, time), primary=row(active, primary_s), pulse=row(active, pulse),
                     no_quench_at_pulse=row(control, pulse),
                     no_quench_half_cycle=row(control, time + .5/electric["rf_frequency_hz"]))

    def batch(particle_ids):
        streams = particle_rngs(rng_seed, particle_ids, "offline_collision_draw_check",
                                sample_group=sample_group)
        return np.array([rng.random(4) for rng in streams]).reshape(-1, 4)

    whole = batch(parent)
    first, missing, last = parent[:17], parent[17:49], parent[49:]
    parts = last[::-1], first[::-1], missing[::-1]
    restored_rows = source.rows_for(np.concatenate(parts), coverage="complete")
    recovered = np.empty_like(whole)
    recovered[restored_rows] = np.concatenate([batch(part) for part in parts])
    if not np.array_equal(recovered, whole):
        raise RuntimeError("随机流依赖调度")

    gas = inputs["gas_environment"]
    geometry = baseline["geometry"]
    guide_end = geometry["guide_length_mm"] / 1000
    hp_end = guide_end + geometry["hp_length_mm"] / 1000
    radius = geometry["r0_mm"] / 1000
    native = baseline["native_geometry"]
    xmin = native["domain_start_x_mm"] / 1000
    xmax = hp_end + (geometry["lp_length_mm"] + native["domain_end_x_margin_mm"]) / 1000
    z_extent = native["domain_halfwidth_z_mm"] / 1000
    query_min = [xmin, native["domain_min_y_mm"] / 1000, -z_extent]
    query_max = [xmax, native["domain_max_y_mm"] / 1000, z_extent]
    test_points = [[guide_end - 1e-6, 0, 0], [guide_end, 0, 0], [hp_end, 0, 0],
                   [hp_end, 0, radius], [xmax + 1e-6, 0, 0]]
    masks = region(test_points, guide_end_m=guide_end, hp_end_m=hp_end, radius_m=radius,
                   query_min_m=query_min, query_max_m=query_max).tolist()
    if masks != ["vacuum", "hp", "lp", "vacuum", "unavailable"]:
        raise RuntimeError("HP/LP 边界离线反例失败")
    cross_section = float(inputs["hs1_example_assumption"]["cross_section_m2"])
    pressure = {row["region_id"]: row["pressure_pa"] for row in gas["regions"]}
    temperature = gas["temperature_k"]
    # Freeze one stationary neutral velocity to isolate the hard-sphere
    # relative-speed and free-flight units using the reference source speed.
    # This conditional calculation does not integrate a thermal HS1 trajectory.
    relative_speed = float(np.linalg.norm(source.velocity_m_s[0]))
    rate = {label: p / (BOLTZMANN_J_K * temperature) * cross_section * relative_speed
            for label, p in pressure.items()}
    uniform = particle_rng(rng_seed, 1, "fixed_relative_speed_free_flight",
                           sample_group=sample_group).random(10000)
    unit_depth = -np.log1p(-uniform)
    source_energy = 0.5 * species.mass_kg * np.sum(source.velocity_m_s**2, axis=1)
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
        "reference": REFERENCE, "catalog_matches": locate_reference(catalog), "input_sha256": digests,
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
            "gas_mass_kg": 28 * ATOMIC_MASS_KG,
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
