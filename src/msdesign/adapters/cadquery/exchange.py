"""Named STEP exchange. All members use the coordinates in which they were supplied."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from ...geometry.electrodes import definition_signature
from ...physics.quantities import real64
from .queries import bounds_m


def _names(name, key):
    instance, part = key
    return ("model_" + quote(name, safe=""), "instance_" + quote(instance, safe=""),
            "body_" + quote(part, safe=""))


def _write(path, name, solids):
    import cadquery as cq

    tree = {}
    for key, shape in solids.items():
        root, branch, leaf = _names(name, key)
        if branch not in tree:
            tree[branch] = cq.Assembly(name=branch)
        tree[branch].add(shape, name=leaf)
    assembly = cq.Assembly(name=root)
    for branch in tree.values():
        assembly.add(branch)
    assembly.export(str(path), exportType="STEP", mode="default")


def _index(name, groups, split):
    members = []
    for key, group in groups.items():
        instance, body = key
        labels = _names(name, key)
        row = dict(instance=instance, body=body, group=group, step_path="/".join(labels))
        if split:
            row["file"] = f"parts/{labels[1]}/{labels[2]}.step"
        members.append(row)
    if split and len({row["file"].casefold() for row in members}) != len(members):
        raise ValueError("Case-insensitive part filename collision")
    scope = "solid_electrodes_only" if all(groups.values()) else "mechanical_bodies"
    return dict(model=name, unit="mm", coordinates="as_placed", assembly="assembly.step",
                scope=scope, members=members)


def step_bytes(solids, *, mode):
    """Plan from the built topology. Spline complexity and STEP entity lengths remain estimates."""
    if mode not in ("assembly", "package", "parts") or not solids:
        raise ValueError("Specify solids and STEP delivery mode")
    body = sum(4096*(1+len(s.Faces())+len(s.Edges())) for s in solids.values())
    return (1 << 16)+body+(body+len(solids)*(1 << 16) if mode == "parts" else 0)


def write_step(path, name, solids, groups, *, mode):
    """Write to a fresh destination. Never publish a partial package."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if mode not in ("assembly", "package", "parts"):
        raise ValueError("Select assembly, package or parts for STEP")
    if mode == "assembly" and path.suffix.lower() not in (".step", ".stp"):
        raise ValueError("Expected .step or .stp assembly")
    if not solids or solids.keys() != groups.keys() or (not all(groups.values()) and
                                                        not all(v is None for v in groups.values())):
        raise ValueError("Each STEP body needs an owner and consistent electrical scope")
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "exchange"
        target.mkdir()
        main = target / "assembly.step"
        _write(main, name, solids)
        if mode == "assembly":
            main.rename(path)
        else:
            index = _index(name, groups, mode == "parts")
            if mode == "parts":
                for row in index["members"]:
                    part = target / row["file"]
                    part.parent.mkdir(parents=True, exist_ok=True)
                    key = row["instance"], row["body"]
                    _write(part, name, {key: solids[key]})
            (target / "geometry.json").write_text(json.dumps(index, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
            target.rename(path)
    return path


def verify_stl(path, *, expected_bounds_m, deflection_m):
    """Validate binary STL and return its digest without a second file read."""
    tolerance = real64(deflection_m)
    if tolerance <= 0:
        raise ValueError("STL deflection must be positive")
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(84)
        count = int.from_bytes(header[80:], "little")
        if not count or path.stat().st_size != 84+50*count:
            raise ValueError("Binary STL length mismatch")
        faces = np.fromfile(stream, [("n", "<3f4"), ("v", "<3f4", 3), ("attr", "<u2")])
    v = faces["v"].astype(float)*.001
    a, b, c = v.transpose(1, 0, 2)
    if not np.isfinite(v).all() or np.any(np.linalg.norm(np.cross(b-a, c-a), axis=1) == 0):
        raise ValueError("Nonfinite STL coordinate or degenerate triangle")
    limits = np.array([v.min(axis=(0, 1)), v.max(axis=(0, 1))])
    if not np.allclose(limits, expected_bounds_m, atol=tolerance, rtol=0):
        raise ValueError("STL bounds exceed tolerance")
    _, indices = np.unique(v.reshape(-1, 3), axis=0, return_inverse=True)
    ids = indices.reshape(-1, 3)
    edges = np.stack((ids, np.roll(ids, 1, axis=1)), axis=2).reshape(-1, 2)
    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if np.any(counts != 2) or len(np.unique(edges, axis=0)) != 2*len(pairs):
        raise ValueError("Open STL edge or inconsistent triangle orientation")
    if np.einsum("ij,ij->", a-a[0], np.cross(b-a, c-a)) <= 0:
        raise ValueError("Closed STL volume must be positive")
    digest = sha256(header)
    digest.update(faces)
    return digest.hexdigest()


def _mesh_limits(deflection_m, angle_rad):
    distance, angle = real64(deflection_m), real64(angle_rad)
    if distance <= 0 or not 0 < angle < np.pi:
        raise ValueError("Expected positive deflection and angle between 0 and π")
    return distance, angle


def surface_meshes(solids, *, deflection_m, angle_rad):
    """Yield each placed identity with its SI vertices and zero-based triangles."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools

    distance, angle = _mesh_limits(deflection_m, angle_rad)
    for key, shape in solids.items():
        # CadQuery's default mesher uses relative tolerance. Install an absolute
        # triangulation on a private copy before reading it through tessellate.
        limit_mm = distance*1000
        # A successful kernel call can still report excessive face deflection.
        # Bound the cost of refinement and always check against the original limit.
        for divisions in (1, 2, 4, 8):
            part = shape.copy(mesh=False)
            mesh = BRepMesh_IncrementalMesh(part.wrapped, limit_mm/divisions, False, angle)
            if not mesh.IsDone():
                raise ValueError(f"Surface meshing failed {key}")
            if BRepTools.Triangulation_s(part.wrapped, limit_mm):
                break
        else:
            raise ValueError(f"Incomplete or inaccurate surface mesh {key}")
        points, cells = part.tessellate(limit_mm, angle)
        if not cells:
            raise ValueError(f"No usable surface {key}")
        yield key, np.array([v.toTuple() for v in points])*1e-3, np.asarray(cells, dtype=np.int64)


def write_meshes(directory, geometry, solids, *, deflection_m, angle_rad):
    """Tessellate the original placed conductors. File ordinals carry no physical voltage."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    distance, angle = _mesh_limits(deflection_m, angle_rad)
    members = []
    bodies = {(instance, e.body.name): e for instance, e in geometry.members}
    groups = geometry.groups
    with TemporaryDirectory(dir=directory.parent) as tmp:
        target = Path(tmp) / "meshes"
        target.mkdir()
        for i, (key, shape) in enumerate(solids.items(), 1):
            part = target / f"electrode-{i}.stl"
            if not shape.exportStl(str(part), tolerance=distance*1000, angularTolerance=angle,
                                   relative=False, ascii=False):
                raise ValueError(f"STL export failed {key}")
            box = bounds_m(shape)
            digest = verify_stl(part, expected_bounds_m=box, deflection_m=distance)
            members.append(dict(instance=key[0], body=key[1], group=groups[key],
                                definition=definition_signature(bodies[key].body), bounds_m=box.tolist(),
                                file=part.name, number=i, sha256=digest))
        index = dict(model=geometry.name, unit="mm", coordinates="as_placed", scope="solid_electrodes_only", members=members,
                     deflection_m=distance, angle_rad=angle, template="electrode-%.stl")
        (target / "geometry.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        target.rename(directory)
    return directory


def _read(path, name, solids, atol_m, atol_m3):
    import cadquery as cq

    expected = {"/".join(_names(name, k)): k for k in solids}
    matched = {}
    for item, label, location, _ in cq.Assembly.importStep(str(path)):
        if label not in expected:
            raise ValueError(f"Undeclared or duplicate STEP body {label}")
        key = expected.pop(label)
        shape = solids[key]
        body = item.moved(location)
        if (not body.isValid() or len(body.Solids()) != 1
                or not np.allclose(bounds_m(shape), bounds_m(body), rtol=0, atol=atol_m)
                # Adaptive integration avoids false differences after STEP reorders trimmed faces.
                or abs(shape.Volume(tol=1e-9)-body.Volume(tol=1e-9))*1e-9 > atol_m3
                or (shape.cut(body).Volume()+body.cut(shape).Volume())*1e-9 > atol_m3):
            raise ValueError(f"STEP shape, placement or volume mismatch {key}")
        matched[key] = body
    if expected:
        raise ValueError(f"Missing STEP body {next(iter(expected))}")
    return matched


def read_step(path, name, solids, groups, *, atol_m=1e-8, atol_m3=1e-12):
    """Match by full member path, then verify every delivered shape in its exchange frame."""
    atol_m, atol_m3 = real64(atol_m), real64(atol_m3)
    if min(atol_m, atol_m3) < 0:
        raise ValueError("Readback tolerance must be nonnegative")
    path = Path(path)
    if path.is_file():
        return _read(path, name, solids, atol_m, atol_m3)
    index = json.loads((path / "geometry.json").read_text(encoding="utf-8"))
    split = (path / "parts").is_dir()
    expected = _index(name, groups, split)
    if index != expected:
        raise ValueError("STEP index does not match assembly, groups or files")
    if split:
        files = {path / row["file"] for row in expected["members"]}
        if files != {p for p in (path / "parts").rglob("*") if p.is_file()}:
            raise ValueError("Missing or extra STEP files")
        for row in expected["members"]:
            key = row["instance"], row["body"]
            _read(path / row["file"], name, {key: solids[key]}, atol_m, atol_m3)
    return _read(path / expected["assembly"], name, solids, atol_m, atol_m3)
