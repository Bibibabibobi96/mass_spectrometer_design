"""Compare COMSOL Java samples with independent MATLAB data saved on 2026-11-20."""
import argparse
import csv
import json
import math
from pathlib import Path

from msdesign.adapters.comsol.particle_tracing import extract_particles, read_particles


def extract_candidate(run, bin_dir, version, input_model, *, space_bytes=None):
    """Read-only candidate_n100 copy with verified block layout only."""
    # The retained candidate_n100 extraction wrote 2,534,168,224 bytes.
    scope = run.scope("read", compile_first=True)
    return extract_particles(scope, bin_dir, version, input_model, solution="sol2", dataset="pdset1",
                             physics_id="cpt", window=3484, stored_blocks=True,
                             output_bytes=2534168224, space_bytes=space_bytes)


def audit(particle_rows: Path, legacy: Path) -> dict:
    release_path = legacy / "comsol/ContractCandidate_release_from_data_file.txt"
    births = [tuple(map(float, s.split())) for s in release_path.read_text().splitlines() if s.strip()]
    if not births or any(len(row) != 6 or not all(map(math.isfinite, row)) for row in births):
        raise ValueError("Historical release requires finite 6D states")
    contexts = tuple(legacy.glob("comsol/*.mph.postprocess.json"))
    if len(contexts) != 1:
        raise ValueError("Expected one historical postprocessing summary")
    context_path, = contexts
    context = json.loads(context_path.read_text())
    times = context["solution_times_s"]
    plane = float(context["detector_z_mm"]) * 1e-3
    if (len(times) < 2 or not all(map(math.isfinite, (*times, plane)))
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("Invalid historical time or detector position")
    legacy_csv = legacy / "results/comsol_detector_events_ContractCandidate.csv"
    with legacy_csv.open(newline="") as file:
        reader = csv.DictReader(file)
        columns = {"Ion", "Event", "Hit", "TofUs", "XMm", "YMm"}
        if not reader.fieldnames or not columns.issubset(reader.fieldnames) or (
            len(reader.fieldnames) != len(set(reader.fieldnames))
        ):
            raise ValueError("Invalid historical event columns")
        events = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Wrong historical event sample width")
            particle = int(row["Ion"])
            if particle in events:
                raise ValueError("Duplicate historical event particle ID")
            for name in ("TofUs", "XMm", "YMm"):
                row[name] = float(row[name])
                if not math.isfinite(row[name]):
                    raise ValueError("Nonfinite historical event")
            events[particle] = row

    if len(events) != len(births) or len(births) != context["particle_count"]:
        raise ValueError("Historical release and event populations differ")
    expected = set(range(1, len(births) + 1))
    if events.keys() != expected or any(
        row["Event"] != "frozen_on_detector" or row["Hit"] != "1" for row in events.values()
    ):
        raise ValueError("Expected the selected 100-particle frozen detector results")

    position_error = velocity_error = time_error = terminal_xy_error = 0.0
    count = 0
    previous = {}
    arrivals = {}
    seen = set()
    for state in read_particles(particle_rows):
        count += 1
        i = state.solution_index
        p = state.particle_id
        if p != state.slot + 1:
            raise ValueError("Native samples violate release numbering")
        if not all(map(math.isfinite, (*state.position_m, *state.velocity_m_s))):
            raise ValueError(f"Nonfinite particle state {i}, {p}")
        if state.slot == 0:
            seen.clear()
        if p not in expected or p in seen:
            raise ValueError(f"Population mismatch at native time {i}")
        seen.add(p)
        if state.slot == len(births) - 1 and seen != expected:
            raise ValueError(f"Missing parent at native time {i}")
        if i > len(times):
            raise ValueError("Java sample exceeds recorded time count")
        time_error = max(time_error, abs(state.time_s - times[i - 1]))
        if i == 1:
            birth = births[p - 1]
            differences = [abs(a - b * 1e-3) for a, b in zip(state.position_m, birth[:3])]
            if not all(map(math.isfinite, differences)):
                raise ValueError("Release position mismatch")
            position_error = max(position_error, *differences)
            differences = [abs(a - b) for a, b in zip(state.velocity_m_s, birth[3:])]
            if not all(map(math.isfinite, differences)):
                raise ValueError("Release velocity mismatch")
            velocity_error = max(velocity_error, *differences)
        # Extrapolate the first descending segment entering the 0.5 mm window to the detector.
        if i > 1 and p not in arrivals:
            old = previous[p]
            z0, z1 = old.position_m[2], state.position_m[2]
            if z0 > plane + .0005 >= z1 > plane:
                ratio = (plane - z0) / (z1 - z0)
                arrivals[p] = tuple(a + ratio * (b - a) for a, b in zip(
                    (old.time_s, *old.position_m[:2]), (state.time_s, *state.position_m[:2])))
        if i == len(times):
            x, y, z = state.position_m
            if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-13)
                       for a, b in zip(previous[p].position_m, state.position_m)):
                raise ValueError(f"No final position plateau for particle {p}")
            if abs(z - plane) > 1e-6:
                raise ValueError(f"Particle {p} outside 1 µm detector freeze tolerance")
            # Historical XY was extrapolated. Check only spatial agreement with the frozen position.
            terminal_xy_error = max(
                terminal_xy_error, abs(x - float(events[p]["XMm"]) * 1e-3),
                abs(y - float(events[p]["YMm"]) * 1e-3),
            )
        previous[p] = state

    if count != len(times) * len(births):
        raise ValueError("Incomplete historical times or particles")
    if arrivals.keys() != expected:
        raise ValueError("Missing incident segment")
    # Historical CSV precision in µs and mm allows tolerances well below sample and freeze limits.
    checks = {
        "extrapolated_tof_error_s": (max(abs(t - float(events[p]["TofUs"])*1e-6)
                                        for p, (t, _, _) in arrivals.items()), 1e-14),
        "extrapolated_xy_error_m": (max(abs(v - float(events[p][name])*1e-3)
                                       for p, (_, x, y) in arrivals.items()
                                       for v, name in ((x, "XMm"), (y, "YMm"))), 1e-10),
        "time_error_s": (time_error, 1e-18),
        "birth_position_error_m": (position_error, 1e-11),
        "birth_velocity_error_m_s": (velocity_error, 1e-8),
        "terminal_xy_error_m": (terminal_xy_error, 1e-6),
    }
    if any(not math.isfinite(error) or error > tolerance for error, tolerance in checks.values()):
        raise ValueError(f"Historical comparison exceeds tolerance {checks}")
    return {
        "particles": len(births),
        "storage_times": len(times),
        "unique_particle_rows": count,
        "identity_basis": "fixed release slots, release states and independent detector events",
        "comparison_scope": "release, stored time grid, detector approach and frozen endpoint",
        **{name: error for name, (error, _) in checks.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("particle_rows", type=Path)
    parser.add_argument("legacy", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.particle_rows, arguments.legacy), ensure_ascii=False))
