"""COMSOL geometry-only projection of translated SI extruded electrodes."""

import csv
import math
from pathlib import Path
import re

import numpy as np

from .batch import _batch


def projection(instrument):
    settings = {}
    bounds = []
    names = set()
    for instance, component, pose in instrument.instances:
        if not np.allclose(pose.rotation, np.eye(3), rtol=0, atol=1e-12):
            raise ValueError("COMSOL projection requires electrodes aligned with the world axes.")
        tx, ty, tz = map(float, pose.translation_m)
        for body in component.electrodes:
            name = f"{instance}__{body.name}"
            if not all(re.fullmatch(r"[A-Za-z0-9_]+", value) for value in (name, body.group)):
                raise ValueError("Native geometry requires ASCII identifiers.")
            if name in names:
                raise ValueError("Duplicate electrode identifier.")
            names.add(name)
            prefix = f"b{len(bounds)}."
            x, y = body.center_m[0] + tx, body.center_m[1] + ty
            z, h = body.z_min_m + tz, body.z_max_m - body.z_min_m
            rectangular = isinstance(body.outer, tuple)
            rx, ry = body.outer if rectangular else (body.outer, body.outer)
            settings.update({prefix + key: value for key, value in {
                "name": name, "group": body.group, "x": x, "y": y, "z": z, "h": h,
                "shape": "Block" if rectangular else "Cylinder", "rx": rx, "ry": ry,
                "cuts": len(body.cuts_m), "bore": int(body.inner is not None),
            }.items()})
            if body.inner is not None:
                ix, iy = body.inner if rectangular else (body.inner, body.inner)
                settings[prefix + "ix"] = ix
                settings[prefix + "iy"] = iy
            for index, (center, size) in enumerate(body.cuts_m):
                for axis, offset, c, length in zip("xyz", (tx, ty, tz), center, size, strict=True):
                    settings[f"{prefix}cut{index}.p{axis}"] = c + offset - length / 2
                    settings[f"{prefix}cut{index}.s{axis}"] = length
            bounds.append((x-rx, x+rx, y-ry, y+ry, z, z+h))
    if not bounds:
        raise ValueError("At least one electrode is required.")
    settings["bodies"] = len(bounds)
    exterior = tuple(func(row[i] for row in bounds) for i, func in enumerate([min, max] * 3))
    return settings, exterior


def geometry_run(bin_dir, bytecode, work, instrument, *, input_model=None, input_identity=None,
                 fingerprint_model=None, projected=None):
    if input_model is None:
        values, _ = projected or projection(instrument)
        settings = dict(values, operation="geometry-build")
    else:
        settings = {"operation": "geometry-read"}
    return _batch(bin_dir, bytecode, work, settings=settings, result="geometry.csv",
                  input_model=input_model, input_identity=input_identity, fingerprint_model=fingerprint_model)


def verify_geometry(path: Path, instrument, *, atol_m=1e-8, projected=None):
    settings, exterior = projected or projection(instrument)
    if not math.isfinite(atol_m) or atol_m < 0:
        raise ValueError("Geometry comparison tolerance must be finite and nonnegative.")
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["length_unit", "domains", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]:
            raise ValueError("Invalid native geometry summary columns.")
        unit, domains, *bounds = next(reader, [])
        if unit != "m" or int(domains) != settings["bodies"] or any(
            not math.isclose(float(actual), expected, abs_tol=atol_m, rel_tol=0)
            for actual, expected in zip(bounds, exterior, strict=True)
        ):
            raise ValueError("Native domain count or exterior bounds differ from the SI input.")
        if next(reader, None) != ["feature", "name", "group", "domain", "volume_m3", "group_domains"]:
            raise ValueError("Missing native electrode selections and measured volumes.")
        selected = set()
        groups = {}
        group_selections = []
        for i in range(settings["bodies"]):
            prefix = f"b{i}."
            tag, name, group, domain, volume, group_domains = next(reader, [])
            if (tag, name, group) != (f"body{i}", settings[prefix + "name"], settings[prefix + "group"]):
                raise ValueError("Native electrode identifiers or groups differ from the SI input.")
            domain = int(domain)
            if domain in selected or not 1 <= domain <= int(domains):
                raise ValueError("Native electrode selections do not partition the domains.")
            selected.add(domain)
            groups.setdefault(group, set()).add(domain)
            group_selections.append((group, set(map(int, group_domains.split()))))
            expected_volume = _expected_volume(settings, prefix)
            volume = float(volume)
            # COMSOL measures curved volumes with its rendering tessellation.
            if not math.isfinite(volume) or volume <= 0 or (
                expected_volume is not None and not math.isclose(volume, expected_volume, rel_tol=0.005)
            ):
                raise ValueError("Native selected electrode volume differs from the SI input.")
        if next(reader, None) is not None:
            raise ValueError("Unexpected native electrode selection.")
        if any(groups[group] != ids for group, ids in group_selections):
            raise ValueError("Native potential-group selections differ from the SI input.")
    return {"domains": int(domains), "bounds_m": tuple(map(float, bounds))}


def _expected_volume(settings, prefix):
    p = lambda key: settings[prefix + key]
    h = p("h")
    if p("shape") == "Cylinder":
        if p("cuts"):
            return None
        return math.pi * h * (p("rx") ** 2 - (p("ix") ** 2 if p("bore") else 0))
    x, y, z = (p(axis) for axis in "xyz")
    rx, ry = p("rx"), p("ry")
    bounds = ((x-rx, x+rx), (y-ry, y+ry), (z, z+h))
    cuts = [
        tuple((p(f"cut{index}.p{axis}"), p(f"cut{index}.p{axis}") + p(f"cut{index}.s{axis}"))
              for axis in "xyz")
        for index in range(p("cuts"))
    ]
    if p("bore"):
        ix, iy = p("ix"), p("iy")
        cuts.append(((x-ix, x+ix), (y-iy, y+iy), (z, z+h)))
    clipped = [
        tuple((max(low, a), min(high, b)) for (low, high), (a, b) in zip(bounds, cut, strict=True))
        for cut in cuts
    ]
    edges = [sorted({low, high, *(value for cut in clipped for value in cut[axis] if low < value < high)})
             for axis, (low, high) in enumerate(bounds)]
    return math.fsum(
        (xb-xa) * (yb-ya) * (zb-za)
        for xa, xb in zip(edges[0], edges[0][1:])
        for ya, yb in zip(edges[1], edges[1][1:])
        for za, zb in zip(edges[2], edges[2][1:])
        if not any(a <= xa < b and c <= ya < d and e <= za < f
                   for ((a, b), (c, d), (e, f)) in clipped)
    )
