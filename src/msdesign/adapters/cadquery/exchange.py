"""Named STEP exchange. All members use the coordinates in which they were supplied."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from ...physics.quantities import real64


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
        raise ValueError("分件文件名在不区分大小写的系统上冲突")
    return dict(model=name, unit="mm", coordinates="as_placed", assembly="assembly.step",
                scope="solid_electrodes_only", members=members)


def write_step(path, name, solids, groups, *, mode):
    """Write to a fresh destination. Never publish a partial package."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if mode not in ("assembly", "package", "parts"):
        raise ValueError("STEP 输出须选择 assembly、package 或 parts")
    if mode == "assembly" and path.suffix.lower() not in (".step", ".stp"):
        raise ValueError("装配文件须使用 .step 或 .stp")
    if not solids or solids.keys() != groups.keys() or not all(groups.values()):
        raise ValueError("STEP 每个电极实体须有唯一归属和电势组")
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


def _bounds(shape):
    b = shape.BoundingBox()
    return np.array([b.xmin, b.ymin, b.zmin, b.xmax, b.ymax, b.zmax])*1e-3


def write_simion_meshes(directory, name, solids, groups, *, deflection_m, angle_rad):
    """Tessellate the original placed conductors. File ordinals carry no physical voltage."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    distance, angle = real64(deflection_m), real64(angle_rad)
    if distance <= 0 or not 0 < angle < np.pi:
        raise ValueError("STL 线偏差须为正，角偏差须在 0 与 π 之间")
    members = []
    with TemporaryDirectory(dir=directory.parent) as tmp:
        target = Path(tmp) / "meshes"
        target.mkdir()
        for i, (key, shape) in enumerate(solids.items(), 1):
            part = target / f"electrode-{i}.stl"
            if not shape.exportStl(str(part), tolerance=distance*1000, angularTolerance=angle,
                                   relative=False, ascii=False):
                raise ValueError(f"STL 导出失败 {key}")
            members.append(dict(instance=key[0], body=key[1], group=groups[key],
                                file=part.name, number=i))
        index = dict(model=name, unit="mm", coordinates="as_placed", scope="solid_electrodes_only", members=members,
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
            raise ValueError(f"STEP 出现未声明或重复的实体 {label}")
        key = expected.pop(label)
        shape = solids[key]
        body = item.moved(location)
        if (not body.isValid() or len(body.Solids()) != 1
                or not np.allclose(_bounds(shape), _bounds(body), rtol=0, atol=atol_m)
                # Adaptive integration avoids false differences after STEP reorders trimmed faces.
                or abs(shape.Volume(tol=1e-9)-body.Volume(tol=1e-9))*1e-9 > atol_m3
                or (shape.cut(body).Volume()+body.cut(shape).Volume())*1e-9 > atol_m3):
            raise ValueError(f"STEP 实体的形状、位置或体积不符 {key}")
        matched[key] = body
    if expected:
        raise ValueError(f"STEP 缺少实体 {next(iter(expected))}")
    return matched


def read_step(path, name, solids, groups, *, atol_m=1e-8, atol_m3=1e-12):
    """Match by full member path, then verify every delivered shape in its exchange frame."""
    atol_m, atol_m3 = real64(atol_m), real64(atol_m3)
    if min(atol_m, atol_m3) < 0:
        raise ValueError("重读容差须非负")
    path = Path(path)
    if path.is_file():
        return _read(path, name, solids, atol_m, atol_m3)
    index = json.loads((path / "geometry.json").read_text(encoding="utf-8"))
    split = (path / "parts").is_dir()
    expected = _index(name, groups, split)
    if index != expected:
        raise ValueError("STEP 交付索引与装配、电势组或分件文件不符")
    if split:
        files = {path / row["file"] for row in expected["members"]}
        if files != {p for p in (path / "parts").rglob("*") if p.is_file()}:
            raise ValueError("STEP 分件文件缺失或多余")
        for row in expected["members"]:
            key = row["instance"], row["body"]
            _read(path / row["file"], name, {key: solids[key]}, atol_m, atol_m3)
    return _read(path / expected["assembly"], name, solids, atol_m, atol_m3)
