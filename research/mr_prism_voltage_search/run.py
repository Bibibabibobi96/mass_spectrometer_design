"""Read-only replay of the archived K=24.5 P1/P2 voltage search."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import atan, degrees, radians
from pathlib import Path
import sqlite3

import numpy as np

from msdesign.components.multi_reflection_tof.prism import (
    PrismPolicy, PrismTarget, PrismTrial, choose_prism_trial, forward_angle_rad,
)

from msdesign.components.multi_reflection_tof.stripe import measure_stripe_phase


CONTRACT = "8e1c001d46ddce16040ce72f212872ce"
VERIFY = "20261212_104810__sim__simion__regional-verify-19332ecf"
BEFORE_FLY = "20261212_105622__sim__simion__mr-prism-8a9889f528d4"
TRUNCATED = "20261212_110550__sim__simion__mr-prism-dc7a067369de"
GENERATION = "9CD234CAF41E8F301DEA24AAD9C23DDE84CECE305696EBD38C7C242A95DB5A30"


def read_bound(root, record):
    path = Path(record["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Outside the supplied old Store: {path}")
    data = path.read_bytes()
    if len(data) != record["bytes"] or sha256(data).hexdigest().upper() != record["sha256"].upper():
        raise ValueError(f"Archived evidence changed: {path}")
    return data


def summarize_callbacks(raw, reference_id, *, cap):
    planes, turns, terminals = [], [], set()
    for line in raw.decode("utf-8-sig").splitlines():
        if line.startswith("PLANE_OBSERVATION_V1: "):
            planes.append(dict(token.split("=", 1) for token in line.split()[1:]))
        elif line.startswith("MR_MIRROR_TURN_V1: "):
            turns.append(json.loads(line.split(": ", 1)[1]))
        elif line.startswith("RF_NATIVE_STATE_V1: "):
            item = json.loads(line.split(": ", 1)[1])
            if item["event"] == "terminal":
                terminals.add(item["particle_id"])
    counts = Counter(item["observation_id"] for item in planes)
    if b"PLANE_OBSERVATION_INCOMPLETE_V1: " in raw or max(counts.values(), default=0) >= cap:
        return None, dict(counts), terminals
    # The turn callback is emitted only after the ordered P2 arming sequence.
    turn = next(item for item in turns if item["particle_id"] == reference_id
                and item["position_mm"][2] > 0)
    turn_t = turn["instrument_time_us"]
    if not turn["bracket_start_us"] <= turn_t <= turn["bracket_end_us"]:
        raise ValueError("Archived turning point is outside its reported time bracket")
    crossing = max((item for item in planes if item["observation_id"] == "p2_low_field_reference"
                    and item["direction"] == "outward" and int(item["particle_id"]) == reference_id
                    and float(item["instrument_time_us"]) < turn_t),
                   key=lambda item: float(item["instrument_time_us"]))
    # Recompute angle from accepted step endpoints, rather than the reported
    # interpolated velocity. Rotations and shifts were identity in this run.
    before, after = (float(crossing["signed_distance_before_mm"]),
                     float(crossing["signed_distance_after_mm"]))
    if not before < 0 <= after:
        raise ValueError("Archived P2 crossing does not bracket the plane in positive direction")
    part = -before / (after - before)
    vy, vz = (
        float(crossing[f"step_start_v{axis}_mm_per_us"]) * (1 - part)
        + float(crossing[f"step_end_v{axis}_mm_per_us"]) * part
        for axis in ("y", "z")
    )
    return (turn["position_mm"][1] * 1e-3, forward_angle_rad(vy, vz)), dict(counts), terminals


def phase_from_native_callbacks(lines, *, particle_id, target_k):
    """Read the archived SIMION callback wire format with SI conversion at the boundary."""
    events = []
    for line in lines:
        prefix, _, body = line.partition(": ")
        if prefix == "MR_MIRROR_TURN_V1":
            row = json.loads(body)
            if row["position_mm"][2] <= 0:
                continue
            row.update(kind="mr_phase_origin", half_cycles=0, direction=0)
        elif prefix == "MR_STRIPE_PHASE_V1":
            row = json.loads(body)
        else:
            continue
        if row["particle_id"] == particle_id:
            if not row["bracket_start_us"] <= row["instrument_time_us"] <= row["bracket_end_us"]:
                raise ValueError("stripe callback time is outside its accepted-step bracket")
            events.append(row)

    return measure_stripe_phase(
        [row["instrument_time_us"] * 1e-6 for row in events],
        np.asarray([row["position_mm"] for row in events]) * 1e-3,
        np.asarray([row["velocity_mm_per_us"] for row in events]) * 1e3,
        [row["kind"] for row in events], [row["half_cycles"] for row in events],
        [row["direction"] for row in events], target_k=target_k,
    )



def replay(old_store, snapshot):
    root, snapshot = Path(old_store).resolve(), Path(snapshot).resolve()
    if snapshot.is_relative_to(root):
        raise ValueError("Supply the confirmed consistent snapshot outside the old Store")
    with sqlite3.connect(snapshot.as_uri() + "?immutable=1", uri=True) as db:
        def path_for(id_, table="runs"):
            path, records = db.execute(f"SELECT path, records FROM {table} WHERE id=?", (id_,)).fetchone()
            return root / path, json.loads(records)

        def receipt(id_, filename, table="runs"):
            path, records = path_for(id_, table)
            return json.loads(read_bound(root, {"path": str(path / filename), **records[filename]}))

        def native_manifest(id_):
            asset, = db.execute("SELECT asset_id FROM native_run_ids WHERE run_id=?", (id_,)).fetchone()
            return receipt(asset, f"runs/{id_}/run_manifest.json", "assets")

        frozen = receipt(CONTRACT, "operating_request.json")
        identity = frozen["identity"]
        fit = identity["request"]["prism_fit"]
        p1 = identity["request"]["resume"]
        first = receipt(p1, "summary.json")
        p1_trace = receipt(p1, "first_prism.json")
        p1_metadata = json.loads(read_bound(root, p1_trace["trajectory"]["manifest"]))["products"]["trajectory"]["metadata"]
        drift = receipt(first["previous_run_id"], "drift_period.json")
        model = receipt(identity["assets"]["conditions"]["asset_id"], "physical_model.json", "assets")
        profile = model["downstream_fixed_grid_workpoint_profile"]
        bounds = model["prism_transport"]["two_prism_injection_l0"]["voltage_polarity_contract"][
            "current_initial_search_window_v"]
        steps = profile["jacobian_relative_step_tiers"]
        target = PrismTarget(0., atan(drift["target_tangent_ratio_vy_over_vz"]),
                             fit["turn_y_tolerance_mm"] * 1e-3, radians(fit["angle_tolerance_degrees"]))
        policy = PrismPolicy(tuple(fit["initial_voltages_v"]), (tuple(bounds["prism_1"]), tuple(bounds["prism_2"])),
                             fit["maximum_trials"], residual_scales=(profile["position_residual_scale_mm"] * 1e-3,
                                                                   radians(profile["angle_residual_scale_degrees"])),
                             relative_steps=tuple(steps[step] for step in ("coarse", "medium", "fine")),
                             rank_tolerance=model["dual_stripe_l0"]["determination_numerics"][
                                 "relative_singular_value_rank_tolerance"])

        def extract(manifest, field_id):
            product = manifest["products"]["trajectory"]
            metadata = product["metadata"]
            raw = read_bound(root, product["data"]["native_stdout"])
            calculated, counts, terminals = summarize_callbacks(raw, drift["reference_particle_id"], cap=64)
            if calculated is None or terminals != {1, 2, 3}:
                raise ValueError(f"Incomplete successful trajectory {manifest['run_id']}")
            posted = metadata["post_prism_observation"]
            mismatch = (calculated[0] - posted["positive_mirror_turn_y_mm"] * 1e-3,
                        calculated[1] - atan(posted["tangent_ratio_vy_over_vz"]))
            if max(map(abs, mismatch)) >= 1e-10:
                raise ValueError(f"Independent replay differs from archived result: {manifest['run_id']}")
            return PrismTrial(tuple(metadata["prism_biases_v"]), field_id, "valid", *calculated)

        trials = []
        for entry in fit["historical_trials"]:
            manifest = json.loads(read_bound(root, entry["manifest"]))
            trials.append(extract(manifest, "historical_previous_generation"))
        result_10 = choose_prism_trial(target, policy, trials, field_id=GENERATION)
        verified = native_manifest(VERIFY)
        if verified["status"] != "success":
            raise ValueError("Historical regional reopen did not succeed")
        before = native_manifest(BEFORE_FLY)
        if any(Path(item["path"]).name.endswith(".process.json") for item in before["outputs"]):
            raise ValueError("Admission failure evidence unexpectedly includes native processes")
        trials.append(PrismTrial(policy.seed_v, GENERATION, "not_started"))
        result_no_fly = choose_prism_trial(target, policy, trials, field_id=GENERATION)
        lost = native_manifest(TRUNCATED)
        raw = next(item for item in lost["outputs"] if Path(item["path"]).name == "operation_0003.stdout.log")
        raw_data = read_bound(root, raw)
        calculated, caps, terminals = summarize_callbacks(raw_data, drift["reference_particle_id"], cap=32)
        if (b"Begin Next Fly" not in raw_data or calculated is not None
                or len(caps) != 5 or set(caps.values()) != {32}):
            raise ValueError("Historical truncation evidence differs from the frozen witness")
        spent = fit["spent_trials"][0]
        if json.loads(read_bound(root, spent["manifest"])) != lost:
            raise ValueError("Historical cap is not bound to the continuation")
        trials.append(PrismTrial(tuple(spent["voltages_v"]), GENERATION, "truncated"))
        result_11 = choose_prism_trial(target, policy, trials, field_id=GENERATION)
        unknown = choose_prism_trial(target, policy, [*trials, replace(trials[-1], status="unknown")],
                                     field_id=GENERATION)
        comparisons = []
        stamp = frozen["stamp"]
        for ordinal in range(12, 21):
            run_id = f"{stamp}__sim__simion__p2-{CONTRACT}-{ordinal}"
            manifest = native_manifest(run_id)
            req = json.loads(read_bound(root, manifest["inputs"]["execution_request"]))["payload"]
            if req["regional_voltage_family"]["generation_sha256"] != GENERATION:
                raise ValueError("Historical P2 used a different field generation")
            observed = extract(manifest, GENERATION)
            proposal = choose_prism_trial(target, policy, trials, field_id=GENERATION)
            difference = None if proposal.voltages_v is None else [
                a - b for a, b in zip(proposal.voltages_v, observed.voltages_v, strict=True)]
            comparisons.append({
                "ordinal": ordinal, "native_run": run_id, "proposal": asdict(proposal),
                "observed_v": observed.voltages_v, "voltage_delta_v": difference,
                "position_residual_mm": (observed.position_m - target.position_m) * 1e3,
                "angle_residual_deg": degrees(observed.angle_rad - target.angle_rad),
            })
            trials.append(observed)
        final = choose_prism_trial(target, policy, trials, field_id=GENERATION)
        first_divergence = next((row["ordinal"] for row in comparisons
                                 if row["proposal"]["action"] != "fly"
                                 or row["voltage_delta_v"] is None
                                 or max(map(abs, row["voltage_delta_v"])) > 1e-7), None)
        for result, flights, fitted in ((result_10, 10, 0), (result_no_fly, 10, 0),
                                       (result_11, 11, 0), (final, 20, 9)):
            if (result.flights, result.fit_points) != (flights, fitted):
                raise ValueError("Historical flight accounting disagrees with raw callbacks")
        last_angle = comparisons[-1]["angle_residual_deg"]
        angle_limit = degrees(target.angle_tolerance_rad)
        if abs(last_angle) <= angle_limit or final.action == "qualified":
            raise ValueError("Historical stopping decision disagrees with the P2 qualification evidence")
        current_stripe_id = "2932af2c28504b38bba12f4df48c92b7"
        current_stripe_record = receipt(current_stripe_id, "stripe_focus.json")
        current_trace = json.loads(read_bound(root, current_stripe_record["trajectory"]["manifest"]))
        stripe_product = current_trace["products"]["trajectory"]
        stripe_drift = receipt("77d05908a30743bc89c35dc8c1b3718f", "drift_period.json")
        stripe_phase = phase_from_native_callbacks(
            read_bound(root, stripe_product["data"]["native_stdout"]).decode("utf-8-sig").splitlines(),
            particle_id=stripe_drift["reference_particle_id"], target_k=stripe_drift["target_period_ratio"],
        )
        stripe_residuals = stripe_phase.residual_m(
            turn_y_m=model["dual_stripe_l0"]["manufactured_design_abs_drift_length_L_mm"] * 1e-3,
            phase_y_m=target.position_m,
        )
        archived_stripe = current_stripe_record["observation"]
        if max(abs(computed - archived_stripe[key] * 1e-3) for computed, key in zip(
                stripe_residuals, ("Stripe_slow_turn_y_minus_L_mm", "Stripe_target_phase_y_minus_origin_mm"),
                strict=True)) >= 1e-12:
            raise ValueError("Current Stripe phase differs from its retained independent result")
        return {
            "contract": CONTRACT, "regional_reopen": verified["run_id"], "field_generation": GENERATION,
            "last_matching_prerequisite": p1, "original_p1_v": p1_metadata["prism_biases_v"],
            "after_10": asdict(result_10), "before_fly_failure": asdict(result_no_fly),
            "old_trial_10_position_residual_mm": (trials[9].position_m - target.position_m) * 1e3,
            "old_trial_10_angle_residual_deg": degrees(trials[9].angle_rad - target.angle_rad),
            "after_truncation": asdict(result_11), "truncated_record_counts": caps,
            "unknown_execution_case": asdict(unknown), "recorded_native_comparisons": comparisons,
            "first_voltage_divergence": first_divergence, "final": asdict(final),
            "last_angle_residual_deg": last_angle, "angle_tolerance_deg": angle_limit,
            "new_flights": 0, "new_p2": final.action == "qualified",
            "current_stripe_callback_crosscheck": {"workpoint": current_stripe_id,
                                                    "phase": asdict(stripe_phase),
                                                    "residuals_m": stripe_residuals},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-store", required=True, type=Path)
    parser.add_argument("--catalog-snapshot", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.old_store, args.catalog_snapshot), indent=2))
