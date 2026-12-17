"""COMSOL geometry-only projection of placed SI electrodes."""

import csv
import math
from pathlib import Path
import re

from scipy.spatial.transform import Rotation

from ...geometry.electrodes import members
from ...geometry.solids import Box, Cylinder, EllipticCylinder, Frustum, Boolean, Moved, bore, half_widths
from .batch import _batch


def projection(geometry):
    settings, bounds = {}, []
    kinds = {Box: "Block", Cylinder: "Cylinder", EllipticCylinder: "ECone", Frustum: "Cone"}
    for i, (instance, electrode) in enumerate(members(geometry)):
        body = electrode.body
        if not all(re.fullmatch(r"[A-Za-z0-9_]+", v) for v in (instance, body.name, electrode.group)):
            raise ValueError("Native geometry requires ASCII identifiers.")
        stem = f"i{len(instance)}_{instance}_"
        prefix = f"b{i}."
        shape = body.shape
        hole = bore(shape)
        cuts = ()
        if isinstance(shape, Boolean) and shape.operation == "difference":
            cuts, shape = shape.tools[int(hole is not None):], shape.base
        if type(shape) not in kinds or any(type(c) is not Moved or type(c.shape) is not Box for c in cuts):
            raise ValueError(f"{instance}/{body.name} 超出 COMSOL 直接投影范围，请核对精确 CAD 导入")
        rx, ry = (shape.bottom_m, shape.top_m) if isinstance(shape, Frustum) else half_widths(shape)
        pose = body.placement
        rv = Rotation.from_matrix(pose.rotation.copy()).as_rotvec()
        angle = math.hypot(*rv)
        x, y, z = pose.translation_m
        values = dict(name=stem+body.name, group=stem+electrode.group, x=x, y=y, z=z,
                      shape=kinds[type(shape)], rx=rx, ry=ry, h=shape.length_m, angle=math.degrees(angle),
                      cuts=len(cuts), bore=int(hole is not None))
        if angle:
            values.update(zip(("ax", "ay", "az"), rv/angle, strict=True))
        if hole:
            values["ix"], values["iy"] = half_widths(hole)
        for j, cut in enumerate(cuts):
            cx, cy, cz = cut.placement.require_translation()
            b = cut.shape
            pos = x+cx-b.width_m/2, y+cy-b.depth_m/2, z+cz
            for axis, point, size in zip("xyz", pos, (b.width_m, b.depth_m, b.length_m), strict=True):
                values[f"cut{j}.p{axis}"] = point
                values[f"cut{j}.s{axis}"] = size
        settings.update({prefix + key: value for key, value in values.items()})
        bounds.append(body.bounds_m)
    settings["bodies"] = len(bounds)
    exterior = tuple(float(v) for axis in range(3) for v in
                     (min(lo[axis] for lo, _ in bounds), max(hi[axis] for _, hi in bounds)))
    return settings, exterior


def geometry_run(bin_dir, bytecode, work, projected, *, input_model=None, input_identity=None,
                 fingerprint_model=None):
    if input_model is None:
        values, _ = projected
        settings = dict(values, operation="geometry-build")
    else:
        settings = {"operation": "geometry-read"}
    return _batch(bin_dir, bytecode, work, settings=settings, result="geometry.csv",
                  input_model=input_model, input_identity=input_identity, fingerprint_model=fingerprint_model)


def verify_geometry(path: Path, projected, *, atol_m=1e-8):
    settings, exterior = projected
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
    if p("shape") == "Cone":
        return None if p("cuts") else math.pi*h*(p("rx")**2 + p("rx")*p("ry") + p("ry")**2)/3
    if p("shape") in ("Cylinder", "ECone"):
        if p("cuts"):
            return None
        return math.pi * h * (p("rx")*p("ry") - (p("ix")*p("iy") if p("bore") else 0))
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
