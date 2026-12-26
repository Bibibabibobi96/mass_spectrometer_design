"""Translate detached SI bodies to COMSOL geometry features, without running a solver."""

import base64
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from ...geometry.curves import Arc, Helix, bezier_spans
from ...geometry.electrodes import definition_signature, grid_members, members, physical_name
from ...geometry.placement import Placement
from ...geometry.solids import (
    Boolean, Box, ConvexPolyhedron, Cylinder, EllipticCylinder, ExactSolid, Extrude, Frustum, Moved,
    Revolve, SolidMeasure, Sweep, bore, half_widths, primitives,
)
from ...physics.quantities import real64
from ..desktop import BoundFiles, file_stamp

_EDGE_INTERVALS = 128
# getArea uses a rendering mesh, which can change when finalizing a union.
GRID_RENDER_RTOL = 0.005


def _numbers(values):
    return " ".join(str(float(x)) for x in values)


def _pose(pose):
    rv = Rotation.from_matrix(pose.rotation.copy()).as_rotvec()
    angle = math.hypot(*rv)
    x, y, z = pose.translation_m
    return dict(x=float(x), y=float(y), z=float(z), angle=math.degrees(angle),
                axis=_numbers(rv/angle if angle else (0, 0, 1)))


def _profile(path):
    for segment in path.segments:
        if isinstance(segment, Arc):
            # Rational quadratic arcs of at most 90 degrees, in the requested direction.
            n = math.ceil(abs(segment.sweep_rad)/(math.pi/2))
            w = math.cos(segment.sweep_rad/(2*n))
            for i in range(n):
                mid = segment.position_m((i+.5)/n)
                pole = segment.center_m+(mid-segment.center_m)/w
                yield (segment.position_m(i/n), pole, segment.position_m((i+1)/n)), w
        else:
            for span in bezier_spans(segment, split_extrema=True):
                if len(span) > 4:
                    raise ValueError("COMSOL curves support at most cubic order, use verified STEP")
                yield span, 1.


def _import_step(path, pose):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in (".step", ".stp"):
        raise ValueError("Exact import requires single-solid STEP")
    return dict(_pose(pose), shape="Import", file=base64.b64encode(str(path).encode()).decode(),
                file_stamp=" ".join(map(str, file_stamp(path))))


def _feature(shape, pose, sources):
    while isinstance(shape, Moved):
        pose = pose.compose(shape.placement)
        shape = shape.shape
    p = _pose(pose)
    if isinstance(shape, Boolean):
        children = (shape.base, *shape.tools)
        p.update(shape=shape.operation.capitalize(), count=len(children))
        for i, child in enumerate(children):
            for key, value in _feature(child, Placement(), sources).items():
                p[f"{i}.{key}"] = value
    elif isinstance(shape, (Extrude, Revolve)):
        p.update(shape=type(shape).__name__)
        if isinstance(shape, Extrude):
            p["h"] = shape.length_m
        for i, (points, w) in enumerate(_profile(shape.profile)):
            p[f"curve{i}"] = _numbers((*np.ravel(points), w))
            p["segments"] = i+1
    elif isinstance(shape, Sweep) and len(shape.path.segments) == 1 and isinstance(shape.path.segments[0], Helix):
        line, = shape.path.segments
        p.update(shape="Helix", rmaj=line.radius_m, rmin=shape.radius_m,
                 turns=line.turns, axialpitch=line.pitch_m, chirality="right" if line.handedness > 0 else "left")
    elif isinstance(shape, ExactSolid):
        key = shape.source_id, shape.version, shape.member
        if not sources or key not in sources:
            raise ValueError(f"Missing verified single-solid STEP {key}")
        return _import_step(sources[key], pose)
    else:
        kinds = {Box: "Block", Cylinder: "Cylinder", EllipticCylinder: "ECone", Frustum: "Cone"}
        if type(shape) not in kinds:
            raise ValueError(f"COMSOL requires verified STEP for {type(shape).__name__}")
        rx, ry = (shape.bottom_m, shape.top_m) if isinstance(shape, Frustum) else half_widths(shape)
        p.update(shape=kinds[type(shape)], rx=rx, ry=ry, h=shape.length_m)
    return p


def _ruled_volume(s):
    """Analytic cases where all coordinate extrema occur on edges."""
    if isinstance(s, Moved):
        return _ruled_volume(s.shape)
    if isinstance(s, ConvexPolyhedron):
        return s.volume_m3
    if isinstance(s, Box):
        return s.width_m*s.depth_m*s.length_m
    if isinstance(s, (Cylinder, EllipticCylinder)):
        return math.pi*math.prod(half_widths(s))*s.length_m
    if isinstance(s, Frustum):
        a, b = s.bottom_m, s.top_m
        return math.pi*s.length_m*(a*a+a*b+b*b)/3
    if bore(s) is not None and len(s.tools) == 1:
        return _ruled_volume(s.base)-_ruled_volume(s.tools[0])
    return None


def measurement_targets(geometry, *, sample_atol_m):
    """Select only installed solids that lack the analytic reference used by projection."""
    targets = tuple((k, e) for k, e in members(geometry) if _ruled_volume(e.body.shape) is None)
    sampled = {(k, e.body.name): sample_atol_m for k, e in targets
               if any(isinstance(s, Sweep) for s in primitives(e.body.shape))}
    if sampled and real64(sample_atol_m) <= 0:
        raise ValueError("Specify the sample bounds tolerance for swept conductors")
    return targets, sampled


def _names(instance, name, group):
    if not isinstance(group, str):
        # The geometric selection represents the whole graded body.
        values = _names(instance, name, name)
        values.update(group="profile_"+values["name"], group_label=values["label"]+" (graded)")
        return values
    path = instance.split("/")
    if not all(re.fullmatch(r"[A-Za-z0-9_]+", v) for v in (*path, name, group)):
        raise ValueError("Native geometry requires ASCII identifiers.")
    # Prefix lengths preserve segment boundaries even for a/b_c and a_b/c.
    stem = f"i{len(path)}_" + "".join(f"{len(v)}_{v}_" for v in path)
    return dict(name=stem+name, group=stem+group,
                label=physical_name((instance, name)), group_label=physical_name((instance, group)))


def projection(geometry, *, ideal_grids=(), sources=None, placed_steps=None, measurements=None,
               sample_atol_m=None):
    """Local source members keep their placement. Verified placed STEP parts are in the assembly frame."""
    entries = members(geometry)
    grids = grid_members(ideal_grids)
    settings = dict(bodies=len(entries), grids=len(grids), definition=definition_signature((geometry, grids)))
    placed_steps = {} if placed_steps is None else dict(placed_steps)
    if placed_steps.keys() - geometry.groups.keys():
        raise ValueError("Installed STEP body mismatch")
    measurements = {} if measurements is None else dict(measurements)
    if measurements.keys() - geometry.groups.keys():
        raise ValueError("Measurement basis must match requested solids")
    sample_atol_m = {} if sample_atol_m is None else dict(sample_atol_m)
    if sample_atol_m.keys() - geometry.groups.keys():
        raise ValueError("Sampled bounds tolerances must match requested solids")
    boxes = []
    for i, (instance, electrode) in enumerate(entries):
        b = electrode.body
        try:
            key = instance, b.name
            values = (_import_step(placed_steps[key], Placement()) if key in placed_steps
                      else _feature(b.shape, b.placement, sources))
        except ValueError as error:
            raise ValueError(f"COMSOL projection failed for {instance}/{b.name}, {error}") from error
        values.update(_names(instance, b.name, electrode.group))
        volume = _ruled_volume(b.shape)
        shape, pose = b.shape, b.placement
        while isinstance(shape, Moved):
            pose, shape = pose.compose(shape.placement), shape.shape
        if isinstance(shape, ConvexPolyhedron):
            values["vertices_m"] = _numbers(pose.position(shape.vertices_m).ravel())
        ref = measurements.get(key)
        if volume is not None:
            ref = SolidMeasure(b.bounds_m, volume, straight_generators=True)
        elif ref is not None and not isinstance(ref, SolidMeasure):
            box, measured_volume = ref
            ref = SolidMeasure(box, measured_volume)
        if ref is not None:
            boxes.append(np.transpose(ref.bounds_m).ravel())
            values["volume"] = ref.volume_m3
            values["bounds"] = _numbers(boxes[-1])
            if ref.straight_generators:
                values["edge_check"] = "on"
                if values["shape"] == "Intersection" and all(
                        v in {"Intersection", "Cylinder", "Cone", "Block", "ECone"}
                        for k, v in values.items() if k.endswith("shape")):
                    values["edge_hull"] = _EDGE_INTERVALS
        elif any(k.endswith("shape") and v == "Import" for k, v in values.items()):
            raise ValueError(f"Exact import of {instance}/{b.name} needs independent installed bounds and volume")
        if key in sample_atol_m:
            tol = real64(sample_atol_m[key])
            if "edge_check" in values:
                raise ValueError("Cannot substitute display samples for edge checks")
            if ref is None or tol <= 0:
                raise ValueError("Sampled bounds require independent reference and positive tolerance")
            values["sample_atol_m"] = tol
        settings.update({f"b{i}.{k}": v for k, v in values.items()})
    for i, boundary in enumerate(grids):
        plane = boundary.plane
        values = _pose(boundary.placement)
        values.update(_names(*plane.key, boundary.group))
        if plane.radius_m is not None:
            values.update(shape="Circle", r=plane.radius_m, area=math.pi*plane.radius_m**2)
        else:
            values.update(shape="Rectangle", widths=_numbers(plane.half_widths_m),
                          area=4*math.prod(plane.half_widths_m))
        boxes.append(np.transpose(boundary.bounds_m).ravel())
        values["bounds"] = _numbers(boxes[-1])
        values["edge_check"] = "on"
        settings.update({f"g{i}.{k}": v for k, v in values.items()})
    exterior = _envelope(boxes) if len(boxes) == len(entries)+len(grids) else None
    return settings, exterior


def run_geometry(scope, bin_dir, version, *, geometry, ideal_grids=(), sources=None,
                 placed_steps=None, measurements=None, sample_atol_m=None, input_model=None, space_bytes=None):
    from .batch import _run_model

    projected = projection(geometry, ideal_grids=ideal_grids, sources=sources,
                           placed_steps=placed_steps, measurements=measurements, sample_atol_m=sample_atol_m)
    bound = BoundFiles(scope.inputs.identify)
    settings, imports = _geometry_settings(projected, input_model, bound)
    inputs = {k: v for k, v in projected[0].items() if not k.endswith((".label", ".group_label"))}
    return _run_model(scope, bin_dir, version, settings=settings, bound=bound,
                      parameters=(inputs, imports),
                      readback=lambda work: verify_geometry(work/"geometry.json", projected),
                      input_model=input_model, space_bytes=space_bytes, source_name="GeometryRun")


def _check_steps(settings, bound=None):
    imports = {}
    for key, value in settings.items():
        if key.endswith(".file"):
            path = Path(base64.b64decode(value).decode())
            if bound is not None:
                imports[key] = bound.identify(path)
            if " ".join(map(str, file_stamp(path))) != settings[key+"_stamp"]:
                raise ValueError(f"STEP changed after projection {path}")
    return imports


def _geometry_settings(projected, input_model, bound=None):
    values = projected[0]
    if input_model is None:
        return dict(values, operation="geometry-build"), _check_steps(values, bound)
    settings = {k: v for k, v in values.items() if k.endswith((".edge_check", ".edge_hull", ".vertices_m"))}
    return dict(settings, operation="geometry-read"), {}


def geometry_batch(bin_dir, bytecode, work, projected, *, input_model=None, input_identity=None,
                 inputs=None):
    from .batch import _batch

    settings, _ = _geometry_settings(projected, input_model)
    return _batch(bin_dir, bytecode, work, settings=settings,
                  input_model=input_model, input_identity=input_identity, inputs=inputs)


def _envelope(boxes):
    a = np.asarray(boxes)
    return tuple(map(float, np.column_stack((a[:, ::2].min(axis=0), a[:, 1::2].max(axis=0))).flat))


def _native_box(item, tag, field):
    box = tuple(map(real64, item.get(field, ())))
    if len(box) != 6 or any(a > b or (tag.startswith("body") and a == b)
                            for a, b in zip(box[::2], box[1::2])):
        raise ValueError(f"{tag} lacks valid solid or grid bounds {field}")
    return box


def _check_edge_volume(item, expected):
    # Each point lies between two edge points on a generator or in a plane
    # bounded by edges. The convex hull therefore recovers a convex solid.
    from scipy.spatial import ConvexHull, QhullError

    points = np.asarray(item.get("edge_samples_m", ()), dtype=float)
    if (points.ndim != 3 or not points.size or points.shape[1:] != (_EDGE_INTERVALS+1, 3)
            or not np.isfinite(points).all()):
        raise ValueError("Missing or invalid native edge samples")
    try:
        coarse, fine = (ConvexHull(points[:, ::stride].reshape(-1, 3)).volume for stride in (2, 1))
    except QhullError as error:
        raise ValueError("Degenerate native edge hull") from error
    if abs(fine-expected)+abs(fine-coarse) > .005*expected:
        raise ValueError("Finalized edge volume differs from design or has not converged")


def verify_geometry(path: Path, projected, *, atol_m=1e-8):
    """Check actual selections. Never infer measured domains or faces from feature order."""
    settings, exterior = projected
    if not math.isfinite(atol_m) or atol_m < 0:
        raise ValueError("Geometry comparison tolerance must be finite and nonnegative.")
    report = json.loads(path.read_text(encoding="utf-8"))
    if "kernel_bounds_m" not in report:
        raise ValueError("Missing kernel bounds marker, extract from original MPH")
    bounds = tuple(map(real64, report["kernel_bounds_m"]))
    count = report["domains"]
    if (report["length_unit"] != "m" or type(count) is not int or count != settings["bodies"]
            or len(bounds) != 6 or any(lo >= hi for lo, hi in zip(bounds[::2], bounds[1::2]))):
        raise ValueError("Native domain count or exterior bounds differ from the SI input.")
    features = report["features"]
    domains, boundaries, unchecked = {}, {}, []
    groups, selections, faces = {}, [], set()
    strict_boxes, sample_boxes = [], []
    sampled, edges, render_errors = {}, {}, {}

    def selection(tag, prefix):
        item = features.pop(tag, None)
        if not item or (item["name"], item["group"]) != (settings[prefix+"name"], settings[prefix+"group"]):
            raise ValueError(f"{tag} selection mismatch for solid, grid or group")
        ids = _ids(item["boundaries"])
        if faces.intersection(ids):
            raise ValueError("Duplicate assembly boundary.")
        faces.update(ids)
        measured = _native_box(item, tag, "kernel_bounds_m")
        reference = settings.get(prefix+"bounds")
        if reference:
            target = np.fromstring(reference, sep=" ")
            limit = settings.get(prefix+"sample_atol_m", atol_m)
            # The transformed object's box and the finalized geometry box can
            # use different conservative margins. Both must contain the solid.
            for label, box in ((tag, measured), ("Assembly", bounds)):
                if np.any((box-target)*np.tile([1,-1], 3) > limit):
                    raise ValueError(f"{label} kernel bounds exclude reference solid {tag}")
            if prefix+"edge_check" in settings:
                measured = _native_box(item, tag, "edge_bounds_m")
                name = "grid/"+item["name"] if tag.startswith("grid") else item["name"]
                edges[name] = measured
                if prefix+"vertices_m" in settings:
                    from scipy.spatial import cKDTree

                    expected = np.fromstring(settings[prefix+"vertices_m"], sep=" ").reshape(-1, 3)
                    actual = np.asarray(item.get("vertices_m"), dtype=float)
                    if actual.shape != expected.shape:
                        raise ValueError(f"{tag} native vertex count mismatch")
                    distance, index = cKDTree(actual).query(expected, p=np.inf)
                    if max(distance) > atol_m or len(set(index)) != len(expected):
                        raise ValueError(f"{tag} native vertex placement mismatch")
                    measured = tuple(np.column_stack((actual.min(axis=0), actual.max(axis=0))).flat)
                    if not np.allclose(measured, edges[name], atol=atol_m, rtol=0):
                        raise ValueError(f"{tag} vertex and edge bounds differ")
            elif prefix+"sample_atol_m" in settings:
                sample_boxes.append(measured)
                measured = _native_box(item, tag, "sample_bounds_m")
                sampled[item["name"]] = measured
            if not np.allclose(measured, target, atol=limit, rtol=0):
                raise ValueError(f"{tag} bounds differ from design or measurement")
            if prefix+"sample_atol_m" not in settings:
                strict_boxes.append(measured)
        return item, ids

    for i in range(count):
        prefix = f"b{i}."
        item, ids = selection(f"body{i}", prefix)
        name, group, domain = item["name"], item["group"], item["domain"]
        if type(domain) is not int or not 1 <= domain <= count or domain in domains.values():
            raise ValueError("Native electrode selections do not partition the domains.")
        domains[name], boundaries[name] = domain, ids
        groups.setdefault(group, set()).add(domain)
        selections.append((group, set(_ids(item["group_domains"]))))
        expected = settings.get(prefix+"volume")
        volume = real64(item["volume_m3"])
        if volume <= 0:
            raise ValueError("Nonpositive domain volume.")
        kind = settings[prefix+"shape"]
        if kind in ("Cylinder", "Cone", "ECone"):
            # getVolume() integrates the rendering mesh. Check the generating
            # dimensions and final edge extrema independently of polygon count.
            actual = tuple(map(real64, item.get("dimensions_m", ())))
            target = [settings[prefix+k] for k in ("rx", "ry", "h")]
            if (item.get("primitive") != kind or len(actual) != 3 or name not in edges
                    or not np.allclose(actual, target, atol=0., rtol=1e-12)):
                raise ValueError(f"{name} native primitive or dimensions differ from design")
        elif prefix+"edge_hull" in settings:
            _check_edge_volume(item, expected)
        elif expected is None:
            unchecked.append(name)
            continue
        elif not math.isclose(volume, expected, rel_tol=0.005):
            raise ValueError("Native selected electrode volume differs from the SI input.")
        render_errors[name] = (volume-expected)/expected
    for i in range(settings["grids"]):
        item, ids = selection(f"grid{i}", f"g{i}.")
        if not math.isclose(real64(item["area_m2"]), settings[f"g{i}.area"], rel_tol=GRID_RENDER_RTOL):
            raise ValueError(f"grid{i} area differs from aperture")
        boundaries["grid/"+item["name"]] = ids
    if any(groups[group] != ids for group, ids in selections):
        raise ValueError("Native potential-group selections differ from the SI input.")
    if features or report["definition"] != settings["definition"]:
        raise ValueError("Native geometry definition differs from the requested solids or grids.")
    # A sampled body cannot establish an exterior limit. Its entire kernel box must
    # lie within the strict envelope before an internal part can be ignored.
    envelope = _envelope(strict_boxes) if strict_boxes else None
    checked = exterior is not None and envelope is not None and np.allclose(envelope, exterior, atol=atol_m, rtol=0)
    if sample_boxes and checked:
        checked = np.allclose(_envelope([envelope, *sample_boxes]), envelope, atol=atol_m, rtol=0)
    if exterior is not None and not checked and not sampled:
        raise ValueError("Combined native bounds differ from independent reference")
    return {"domains": count, "bounds_m": envelope if checked else None, "kernel_bounds_m": bounds,
            "boundaries": boundaries, "domain_ids": domains, "unchecked_volumes": tuple(unchecked),
            "bounds_checked": checked, "edge_bounds_m": edges, "sample_bounds_m": sampled,
            "relative_render_volume_errors": render_errors}


def _ids(values):
    if not values or any(type(i) is not int or i < 1 for i in values) or len(set(values)) != len(values):
        raise ValueError("Expected distinct positive native IDs")
    return tuple(values)
