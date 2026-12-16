"""比较 COMSOL Java 原始提取与 2026-11-20 MATLAB 留存的独立证据。"""
import argparse
import csv
import json
import math
from pathlib import Path

from msdesign.adapters.comsol import read_particles


def extract_candidate(run, bin_dir, cache, version, input_model, *, space_bytes=None):
    """仅供已确认分块布局的 candidate_n100 只读副本。"""
    from msdesign.adapters.comsol import compiled_class, batch_key, particle_read
    bytecode = compiled_class(run,bin_dir,cache,version)
    options = dict(solution="sol2",dataset="pdset1",physics_id="cpt",window=3484,stored_blocks=True)
    digest = run.fingerprint(input_model)
    key = batch_key(bin_dir, bytecode, version, "particle-read", options, input_identity=digest)
    def prepare(work):
        return particle_read(bin_dir, bytecode, work, input_model=input_model,
                             input_identity=digest, fingerprint_model=run.fingerprint, **options).argv
    def validate(work):
        if not (work/"particles-info.csv").is_file() or not (work/"particles.csv").stat().st_size:
            raise ValueError("旧模型粒子提取未完成")
    # The retained candidate_n100 extraction wrote 2,534,168,224 bytes of CSV.
    return run.native("read", key, prepare, validate=validate,
                      space={run.root: max(space_bytes or 0, Path(input_model).stat().st_size + 2534168224)}) / "particles.csv"


def audit(java_csv: Path, legacy: Path) -> dict:
    release_path = legacy / "comsol/ContractCandidate_release_from_data_file.txt"
    births = [tuple(map(float, s.split())) for s in release_path.read_text().splitlines() if s.strip()]
    if not births or any(len(row) != 6 or not all(map(math.isfinite, row)) for row in births):
        raise ValueError("旧释放证据须包含有限的六维初态。")
    contexts = tuple(legacy.glob("comsol/*.mph.postprocess.json"))
    if len(contexts) != 1:
        raise ValueError("旧证据须有唯一的后处理摘要。")
    context_path, = contexts
    context = json.loads(context_path.read_text())
    times = context["solution_times_s"]
    plane = float(context["detector_z_mm"]) * 1e-3
    if (len(times) < 2 or not all(map(math.isfinite, (*times, plane)))
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("旧储存时刻或探测器位置无效。")
    legacy_csv = legacy / "results/comsol_detector_events_ContractCandidate.csv"
    with legacy_csv.open(newline="") as file:
        reader = csv.DictReader(file)
        columns = {"Ion", "Event", "Hit", "TofUs", "XMm", "YMm"}
        if not reader.fieldnames or not columns.issubset(reader.fieldnames) or (
            len(reader.fieldnames) != len(set(reader.fieldnames))
        ):
            raise ValueError("旧事件列无效。")
        events = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("旧事件样本列数错误。")
            particle = int(row["Ion"])
            if particle in events:
                raise ValueError("旧事件粒子 ID 重复。")
            for name in ("TofUs", "XMm", "YMm"):
                row[name] = float(row[name])
                if not math.isfinite(row[name]):
                    raise ValueError("旧事件含非有限值。")
            events[particle] = row

    if len(events) != len(births) or len(births) != context["particle_count"]:
        raise ValueError("旧证据的释放和事件母群不一致。")
    expected = set(range(1, len(births) + 1))
    if events.keys() != expected or any(
        row["Event"] != "frozen_on_detector" or row["Hit"] != "1" for row in events.values()
    ):
        raise ValueError("旧证据不是所选 100 粒子同一冻结探测器结果。")

    position_error = velocity_error = time_error = terminal_xy_error = 0.0
    count = 0
    previous = {}
    arrivals = {}
    seen = set()
    for state in read_particles(java_csv):
        count += 1
        i = state.solution_index
        p = state.particle_id
        if p != state.slot + 1:
            raise ValueError("原生样本不符合该固定释放序号布局。")
        if not all(map(math.isfinite, (*state.position_m, *state.velocity_m_s))):
            raise ValueError(f"非有限粒子状态 {i}, {p}")
        if state.slot == 0:
            seen.clear()
        if p not in expected or p in seen:
            raise ValueError(f"原生时刻 {i} 粒子 ID 母群不一致。")
        seen.add(p)
        if state.slot == len(births) - 1 and seen != expected:
            raise ValueError(f"原生时刻 {i} 缺少母粒子。")
        if i > len(times):
            raise ValueError("Java 抽样的时刻数超出旧记录。")
        time_error = max(time_error, abs(state.time_s - times[i - 1]))
        if i == 1:
            birth = births[p - 1]
            differences = [abs(a - b * 1e-3) for a, b in zip(state.position_m, birth[:3])]
            if not all(map(math.isfinite, differences)):
                raise ValueError("释放位置无法对应。")
            position_error = max(position_error, *differences)
            differences = [abs(a - b) for a, b in zip(state.velocity_m_s, birth[3:])]
            if not all(map(math.isfinite, differences)):
                raise ValueError("释放速度无法对应。")
            velocity_error = max(velocity_error, *differences)
        # 独立重建旧例的入射段。首个进入 0.5 mm 窗口的下降段外推至检测面。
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
                raise ValueError(f"粒子 {p} 的末端储存点未形成位置平台。")
            if abs(z - plane) > 1e-6:
                raise ValueError(f"粒子 {p} 未在旧检测器平面 1 µm 冻结邻域内。")
            # 旧 XY 是向探测面外推的事件位置。这里只核与冻结位置的空间一致性。
            terminal_xy_error = max(
                terminal_xy_error, abs(x - float(events[p]["XMm"]) * 1e-3),
                abs(y - float(events[p]["YMm"]) * 1e-3),
            )
        previous[p] = state

    if count != len(times) * len(births):
        raise ValueError("旧时刻数或粒子结果覆盖不全。")
    if arrivals.keys() != expected:
        raise ValueError("缺少入射段")
    # 旧 CSV 以微秒、毫米保留有效数字，容差远小于原生采样间隔及冻结容差。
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
        raise ValueError(f"旧输出对照超差：{checks}")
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
    parser.add_argument("java_csv", type=Path)
    parser.add_argument("legacy", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.java_csv, arguments.legacy), ensure_ascii=False))
