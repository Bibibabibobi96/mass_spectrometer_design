"""Axisymmetric AC/DC magnetostatics. Lab Z is the axis, positive current follows +phi."""

import json
from pathlib import Path

import numpy as np

from ...geometry.extent import Extent
from ...physics.quantities import array64, integer, real64
from .batch import _run_model, _settings


def _definition(sources, bounds_m, mesh_level):
    box = Extent(*bounds_m)
    r, _, z1 = box.high_m
    z0 = box.low_m[2]
    mesh_level = integer(mesh_level)
    if box.low_m[:2] != (-r, -r) or box.high_m[1] != r or not 1 <= mesh_level <= 9:
        raise ValueError("Use a cylindrical air domain centred on Z with equal X/Y radii and mesh level 1 to 9")
    if not sources:
        raise ValueError("Specify at least one winding or permanent magnet")
    config = dict(operation="magnetic-solve", radius=r, bottom=z0, top=z1, mesh=mesh_level, count=len(sources))
    assigned = []
    keys = {"winding": {"current_a", "turns"}, "permanent": {"remanence_t", "mu_r"}, "pole": {"mu_r"}}
    for i, part in enumerate(sources, 1):
        kind = part.get("kind")
        if kind not in keys or set(part) != {"kind", "r_m", "z_m"} | keys[kind]:
            raise ValueError("Specify winding, permanent magnet or linear pole with matching dimensions and inputs")
        a, b = map(real64, part["r_m"])
        c, d = map(real64, part["z_m"])
        if not (0 <= a < b < r and z0 < c < d < z1) or (kind == "winding" and a == 0):
            raise ValueError("Keep each annulus inside the air cylinder and windings away from the axis")
        if any(max(a, u) < min(b, v) and max(c, w) < min(d, x) for u, v, w, x in assigned):
            raise ValueError("Magnetic domains must not overlap")
        assigned.append((a, b, c, d))
        row = dict(kind=kind, r0=a, r1=b, z0=c, z1=d)
        row.update({k: integer(part[k]) if k == "turns" else real64(part[k]) for k in sorted(keys[kind])})
        if row.get("turns", 1) < 1 or row.get("mu_r", 1.) <= 0:
            raise ValueError("Specify positive turns and relative permeability")
        config.update({f"ms{i}_{k}": value for k, value in row.items()})
    if all(item["kind"] == "pole" for item in sources):
        raise ValueError("Add a winding or permanent magnet to excite the poles")
    return config


def _values(work, config, rz):
    result = json.loads((work/"magnetic.json").read_text(encoding="utf-8"))
    expected = [0., float(config["radius"]), float(config["bottom"]), float(config["top"])]
    if (result["mesh"] != int(config["mesh"]) or result["triangles"] < 1 or result["order"] != 3
            or not np.allclose(result["bounds"], expected, atol=0., rtol=1e-12)):
        raise ValueError("Unexpected magnetic domain or mesh")
    samples = array64(result["rz_m_Brz_T"])
    if rz is not None and (samples.shape != (len(rz), 4) or not np.array_equal(samples[:, :2], rz)):
        raise ValueError("Magnetic field samples do not match the requested coordinates")
    return samples


def solve_magnetic(scope, bin_dir, version, *, sources, bounds_m, mesh_level, space_bytes=None):
    """Save one solution independently of all subsequent probe requests."""
    config = _definition(sources, bounds_m, mesh_level)
    work, _ = _run_model(scope, bin_dir, version, source_name="MagneticRun", input_model=None,
                         settings=config, readback=lambda work: _values(work, config, None), space_bytes=space_bytes)
    return work


def validate_magnetic(sources, bounds_m, points_m, *, mesh_level=1):
    _probes(_definition(sources, bounds_m, mesh_level), points_m)


def _probes(config, points_m):
    p = array64(points_m)
    if p.ndim != 2 or not len(p) or p.shape[1] != 3:
        raise ValueError("Specify laboratory xyz probes")
    r, z = np.hypot(p[:, 0], p[:, 1]), p[:, 2]
    if max(r) >= float(config["radius"]) or min(z) <= float(config["bottom"]) or max(z) >= float(config["top"]):
        raise ValueError("Keep magnetic probes inside the air cylinder")
    for i in range(1, int(config["count"])+1):
        a, b, c, d = (float(config[f"ms{i}_{k}"]) for k in ("r0", "r1", "z0", "z1"))
        if ((a <= r) & (r <= b) & (c <= z) & (z <= d)).any():
            raise ValueError("Magnetic probes require vacuum away from source and material interfaces")
    return p, r, z


def read_magnetic(scope, bin_dir, version, model, *, points_m, space_bytes=None):
    """Reopen the stored solution only. Rotate each unique r,z reading into laboratory xyz."""
    model = Path(model)
    config = _settings(model.parent, "magnetic-solve")
    p, r, z = _probes(config, points_m)
    rz, index = np.unique(np.column_stack((r, z)), axis=0, return_inverse=True)
    config.update(operation="magnetic-read", probes=";".join(f"{x},{y}" for x, y in rz))
    work, data = _run_model(scope, bin_dir, version, source_name="MagneticRun", settings=config, input_model=model,
                            readback=lambda work: _values(work, config, rz), space_bytes=space_bytes)
    radial, axial = data[index.ravel(), 2:].T
    unit = np.divide(p[:, :2], r[:, None], out=np.zeros_like(p[:, :2]), where=r[:, None] > 0)
    return work, np.column_stack((unit*radial[:, None], axial))
