"""Native PA instances for one installed electrostatic boundary problem."""

import json

import numpy as np

from ...fields.coverage import Coverage, FieldWindow
from ...geometry.extent import Extent
from ..desktop import file_stamp
from .inputs import _absolute, pa_header

TRANSFER = "nodal-trilinear-v1"


def plan_windows(problem, domain, accuracy, *, whole, local):
    """Translate a chosen decomposition to integer PA spans. Empty local means one full solve.

    local maps each source to (computed, reliable, active). Physical margins require evidence.
    """
    base, limits = accuracy.cartesian_limits(domain)

    def window(name, computed, reliable, active, targets):
        span = np.subtract(computed.high_m, computed.low_m)
        limit = np.min([base, *targets], axis=0)
        counts = span/limit
        pitch = np.minimum(limit, span/np.maximum(2, np.ceil(counts-4*np.spacing(counts))))
        return FieldWindow(problem, name, computed, reliable, active, pitch)

    windows = [window(whole, domain, domain, domain, [] if local else [h for _, h in limits])]
    # Plan larger windows first. A demand wholly served by inner windows must
    # not promote the entire enclosing PA to the finest resolution.
    def spans(name):
        area = local[name][2]
        return tuple(np.subtract(area.high_m, area.low_m))

    for name in sorted(local, key=spans, reverse=True):
        computed, reliable, active = local[name]
        inner = [a for _, _, a in local.values() if active != a and active.encloses(a)]
        targets = [w.spacing_m for w in windows if w.active.encloses(active) and w.active != active]
        for box, h in limits:
            if not active.intersects(box, volume=True):
                continue
            part = Extent(np.maximum(box.low_m, active.low_m), np.minimum(box.high_m, active.high_m))
            if not part.covered_by(inner):
                targets.append(h)
        windows.append(window(name, computed, reliable, active, targets))
    result = Coverage(domain, windows)
    result.require(accuracy)
    return result


def grid_header(path, meta, watch):
    """A cropped response must retain both its transfer method and its actual PA family."""
    if "parent" in meta and meta.get("transfer") != TRANSFER:
        raise ValueError("局部 PA 缺少可信的父响应节点传递依据")
    side = path.with_suffix(".pa-surf")
    if watch:
        watch(side)
    size = side.stat().st_size if side.is_file() else 0
    expected = meta.get("surface_bytes") if meta.get("surface") == "fractional" else 0
    if size != expected:
        raise ValueError("实际分数表面与求解时的伴随文件不符")
    with path.open("rb") as stream:
        sym, maximum, nx, ny, nz, flags, pitch = pa_header(stream)
    if (path.suffix != ".pa0" or sym != 1 or flags & 7 or not 0 < maximum < np.inf
            or min(nx, ny, nz) < 3 or [nx, ny, nz] != meta["shape"]
            or not np.allclose(np.multiply(pitch, .001), meta["pitch_m"], atol=0., rtol=2e-15)):
        raise ValueError("实际 PA 网格与声明不符")
    return (side if size else None), maximum, pitch


def native_windows(coverage, arrays, accuracy, *, watch=None):
    """Match physical definitions and actual SI grids before allocating a workbench slot."""
    if type(coverage) is not Coverage or set(arrays) != {w.source for w in coverage.windows}:
        raise ValueError("实际 PA 与取场窗口须一一对应")
    coverage.require(accuracy)
    by_path, parents = {}, {}
    result = []
    for w in coverage.windows:
        path = _absolute(arrays[w.source])
        if path in by_path and w.reliable != by_path[path].reliable:
            raise ValueError("共用同一 PA 的多个取场盒须声明相同的可信区")
        by_path[path] = w
        if watch:
            watch(path)
            watch(path.with_suffix(".json"))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="ascii"))
        surface, _, pitch = grid_header(path, meta, watch)
        nx, ny, nz = meta["shape"]
        step = np.multiply(pitch, .001)
        origin = np.asarray(meta["origin_m"])
        size = np.subtract([nx, ny, nz], 1)*step
        if (meta.get("problem") != w.problem
                or not np.allclose(step, w.spacing_m, atol=0., rtol=2e-15)
                or not np.array_equal(origin, w.computed.low_m)
                or not np.allclose(origin+size, w.computed.high_m, atol=8*np.spacing(size), rtol=0.)):
            raise ValueError(f"{w.source} 的共同边界、位姿或实际 PA 网格不符")
        if not coverage.domain.encloses(w.computed):
            raise ValueError("须使用共同边界内的原生可调 PA0")
        if "parent" in meta:
            parents[path] = _absolute(meta["parent"])
            present = {row[0] for row in meta["owners"] if np.all(np.asarray(row[4]) <= size)
                       and np.all(np.asarray(row[5]) >= 0)}
            if not set(range(1, len(meta["groups"])+1)) <= present:
                raise ValueError("局部响应缺少实际参考电极")
            if (np.any(np.less_equal(w.reliable.low_m, w.computed.low_m))
                    or np.any(np.greater_equal(w.reliable.high_m, w.computed.high_m))):
                raise ValueError("局部可信区须避开转移边界的六个面")
        elif w.computed != coverage.domain:
            raise ValueError("独立局部解缺少共同物理边界")
        entry = dict(source=w.source, path=path, surface=surface, origin=tuple(origin*1e3),
                     active=tuple(np.multiply((*w.active.low_m, *w.active.high_m), 1e3)),
                     pitch=pitch, shape=(nx, ny, nz), meta=meta,
                     reliable_m=(*w.reliable.low_m, *w.reliable.high_m))
        result.append(entry)
    # Each link strictly shrinks inside a cropped parent. A cycle cannot satisfy this.
    for path, parent in parents.items():
        if parent not in by_path:
            raise ValueError("覆盖中缺少生成局部解的父响应")
        outer, child = by_path[parent], by_path[path]
        if (not outer.reliable.encloses(child.computed)
                or any(x > y for x, y in zip(child.spacing_m, outer.spacing_m))):
            raise ValueError("子域须从足够精细的直接父响应可信区取得全部边界")
    return tuple(result)


def install(work, rows, cfg, evidence, inputs, dependencies):
    """First slot is the carrier. Each slot has a private native Fast Adjust family."""

    first = cfg["domains"][0]
    evidence["windows"] = []
    evidence["problem"] = rows[0]["meta"]["problem"]
    cfg["windows"] = [row["active"] for row in rows]
    for slot, row in enumerate(rows, 1):
        path = row["path"]
        if slot > 1:
            name = f"window{slot}"
            for part in row["copies"]:
                target = work/(name+part.suffix)
                inputs.stage_copy(part, target, expected=dependencies[str(part.resolve())])
                evidence["arrays"].append(target.name)
            cfg["domains"].append(dict(pa=name+".pa0", origin=row["origin"], scale=1.,
                                       voltages=first["voltages"]))
        cfg["domains"][slot-1].update(shape=row["shape"], pitch=row["pitch"])
        labels = path.with_suffix(".pa#")
        evidence["windows"].append(dict(source=row["source"], origin_m=row["meta"]["origin_m"],
                                        active_mm=row["active"], reliable_m=row["reliable_m"],
                                        shape=row["shape"], pitch_mm=row["pitch"],
                                        owners=row["meta"]["owners"], labels=labels.as_posix(), stamp=file_stamp(labels)))
    for point in cfg["probes"]:
        point[3] = next((i for i, box in enumerate(cfg["windows"], 1)
                         if all(box[j] <= point[j] <= box[j+3] for j in range(3))), None)
        if point[3] is None:
            raise ValueError("探针超出共同取场范围")
