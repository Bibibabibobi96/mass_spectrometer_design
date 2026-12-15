"""COMSOL geometry-only projection of translated SI extruded electrodes."""

import csv
import math
from pathlib import Path
import re

import numpy as np

from . import _batch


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


def geometry_run(bin_dir, bytecode, work, instrument, *, input_model=None):
    if input_model is None:
        settings, _ = projection(instrument)
        settings["operation"] = "geometry-build"
    else:
        settings = {"operation": "geometry-read"}
    return _batch(bin_dir, bytecode, work, settings=settings, result="geometry.csv", input_model=input_model)


def verify_geometry(path: Path, instrument, *, atol_m=1e-8):
    settings, exterior = projection(instrument)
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
        if next(reader, None) != ["feature", "name", "group"]:
            raise ValueError("Missing native electrode labels.")
        expected = [[f"body{i}", settings[f"b{i}.name"], settings[f"b{i}.group"]]
                    for i in range(settings["bodies"])]
        if list(reader) != expected:
            raise ValueError("Native electrode identifiers or groups differ from the SI input.")
    return {"domains": int(domains), "bounds_m": tuple(map(float, bounds))}
