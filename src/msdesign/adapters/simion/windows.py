"""Native PA instances for one installed electrostatic boundary problem."""

import json

import numpy as np

from ...fields.coverage import Coverage, FieldWindow
from ..desktop import file_stamp
from .inputs import _absolute, pa_header


def plan_windows(problem, domain, accuracy, *, whole, local):
    """Translate a chosen decomposition to integer PA spans. Empty local means one full solve.

    local maps each source to (computed, reliable, active). Physical margins require evidence.
    """
    base, limits = accuracy.cartesian_limits(domain)

    def window(name, computed, reliable, active, targets):
        span = np.subtract(computed.high_m, computed.low_m)
        limit = np.min([base, *targets], axis=0)
        pitch = np.minimum(limit, span/np.maximum(2, np.ceil(span/limit)))
        return FieldWindow(problem, name, computed, reliable, active, pitch)

    windows = [window(whole, domain, domain, domain, [] if local else [h for _, h in limits])]
    for name, (computed, reliable, active) in local.items():
        targets = [windows[0].spacing_m, *(h for box, h in limits if active.intersects(box, volume=True))]
        windows.append(window(name, computed, reliable, active, targets))
    result = Coverage(domain, windows)
    result.require(accuracy)
    return result


def native_windows(coverage, arrays, accuracy, *, watch=None):
    """Match physical definitions and actual SI grids before allocating a workbench slot."""
    if type(coverage) is not Coverage or set(arrays) != {w.source for w in coverage.windows}:
        raise ValueError("实际 PA 与取场窗口须一一对应")
    coverage.require(accuracy)
    roots, parents = set(), set()
    result = []
    for w in coverage.windows:
        path = _absolute(arrays[w.source])
        if watch:
            watch(path)
            watch(path.with_suffix(".json"))
        meta = json.loads(path.with_suffix(".json").read_text(encoding="ascii"))
        with path.open("rb") as stream:
            sym, _, nx, ny, nz, flags, pitch = pa_header(stream)
        step = np.multiply(pitch, .001)
        origin = np.asarray(meta["origin_m"])
        size = np.subtract([nx, ny, nz], 1)*step
        if (sym != 1 or flags & 7 or min(nx, ny, nz) < 3 or meta.get("problem") != w.problem
                or meta["shape"] != [nx, ny, nz] or not np.allclose(step, meta["pitch_m"], atol=0., rtol=2e-15)
                or not np.allclose(step, w.spacing_m, atol=0., rtol=2e-15)
                or not np.array_equal(origin, w.computed.low_m)
                or not np.allclose(origin+size, w.computed.high_m, atol=8*np.spacing(size), rtol=0.)):
            raise ValueError(f"{w.source} 的共同边界、位姿或实际 PA 网格不符")
        if path.suffix != ".pa0" or not coverage.domain.encloses(w.computed):
            raise ValueError("须使用共同边界内的原生可调 PA0")
        if "parent" in meta:
            parents.add(_absolute(meta["parent"]))
            present = {row[0] for row in meta["owners"] if np.all(np.asarray(row[4]) <= size)
                       and np.all(np.asarray(row[5]) >= 0)}
            if not set(range(1, len(meta["groups"])+1)) <= present:
                raise ValueError("局部响应缺少实际参考电极")
            if (np.any(np.less_equal(w.reliable.low_m, w.computed.low_m))
                    or np.any(np.greater_equal(w.reliable.high_m, w.computed.high_m))):
                raise ValueError("局部可信区须避开转移边界的六个面")
        elif w.computed == coverage.domain:
            roots.add(path)
        else:
            raise ValueError("独立局部解缺少共同物理边界")
        entry = dict(source=w.source, path=path, origin=tuple(origin*1e3),
                     active=tuple(np.multiply((*w.active.low_m, *w.active.high_m), 1e3)),
                     pitch=pitch, shape=(nx, ny, nz), meta=meta,
                     reliable_m=(*w.reliable.low_m, *w.reliable.high_m))
        result.append(entry)
    if not parents <= roots:
        raise ValueError("覆盖中缺少生成局部解的父响应")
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
            for part in row["files"]:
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
