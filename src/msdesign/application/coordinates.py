"""Install explicitly attached study inputs. Never infer attachment from coincident positions."""

from dataclasses import replace

import numpy as np

from ..assemblies.assembly import Assembly, as_assembly, installed_design
from ..assemblies.measurements import Location, sites
from ..geometry.electrodes import physical_name
from ..geometry.measurement import Section
from ..geometry.placement import Placement
from ..geometry.solids import Box
from ..physics.quantities import array64, integer


def references(design):
    """Selectable study frames, including named subassemblies and design-path endpoints."""
    def walk(assembly, prefix):
        for mount in assembly.mounts:
            path, part = prefix+mount.name, mount.part
            yield path, ""
            child = installed_design(part)
            if isinstance(child, Assembly):
                for key in getattr(part, "frames", {}):
                    yield path, key
                yield from walk(child, path+"/")
            else:
                for key in sites(part):
                    yield path, key
                if hasattr(part, "path_section"):
                    yield path, 0.
                    yield path, 1.
    if design is not None:
        yield from walk(as_assembly(design), "")


def _source(source, frame):
    if source.origin or source.state_kind != "birth":
        raise ValueError("Keep recorded emission or secondary births in their original lab frame")
    if source.shape == "table":
        # Keep identifiers out of floating-point arrays, including IDs above 2**53.
        states = array64([row[3:] for row in source.rows])
        if states.ndim != 2 or states.shape[1] != 6:
            raise ValueError("Specify table positions and velocities in the selected local frame")
        rows = tuple((*row[:3], *p, *v) for row, p, v in zip(
            source.rows, frame.position(states[:, :3]), frame.vector(states[:, 3:]), strict=True))
        return replace(source, rows=rows)
    axes = frame.compose(Placement(source.rotation)) if source.rotation else frame
    return replace(source, center_m=tuple(frame.position(source.center_m)), rotation=tuple(map(tuple, axes.rotation)))


def _gas(gas, frame):
    if gas.kind == "uniform":
        return replace(gas, velocity_m_s=tuple(frame.vector(gas.velocity_m_s)))
    normal = frame.rotation[:, ("x", "y", "z").index(gas.axis)]
    origin = float(normal @ frame.translation_m)
    return replace(gas, axis=tuple(normal), knots_m=tuple(origin+s for s in gas.knots_m),
                   velocities_m_s=tuple(tuple(frame.vector(v)) for v in gas.velocities_m_s))


def _plates(assembly, faces, groups):
    positions = []
    geometry, _ = assembly.electrical("Axial")
    electrodes = {(key, e.body.name): e for key, e in geometry.members}
    for (key, name, side), group in zip(faces, groups, strict=True):
        electrode = electrodes[key, name]
        b = electrode.body
        if (not isinstance(b.shape, Box) or not np.allclose(b.placement.rotation[:2, 2], 0., atol=1.e-12)
                or len(electrode.terminals) != 1 or group != physical_name((key, electrode.terminals[0]))):
            raise ValueError("An axial plate must face lab Z and belong to its specified potential group")
        positions.append(b.bounds_m[("min", "max").index(side)][2])
    if np.any(np.diff(positions) <= 0):
        raise ValueError("Axial faces must remain in increasing order")
    return tuple(positions)


def _expanded(low, high, margins):
    values = array64(margins)
    if values.shape != (2, 3) or np.any(values[0] > 0) or np.any(values[1] < 0):
        raise ValueError("Enter nonpositive lower and nonnegative upper margins")
    return tuple(map(tuple, (low, high) + values))


def resolve(design, study):
    links = study.bindings
    if design is None or not isinstance(links, dict):
        raise ValueError("Coordinate bindings require an installed design")
    unknown = links.keys()-{"source", "gas", "plane", "capture", "probes", "stations", "line",
                            "bounds", "refinements", "axial"}
    if unknown or len(links.keys() & {"probes", "stations", "line"}) > 1:
        raise ValueError(f"Unknown bindings {unknown} or multiple prescriptions for probes")
    assembly = as_assembly(design)
    parts = assembly.instances

    def site(ref):
        key, feature = ref
        if feature == "":
            return Section(assembly.extract(key, installed=True).placement)
        if key not in parts:
            return Section(assembly.frame(key, feature))
        if isinstance(feature, list):
            feature = tuple(feature)
        return Location(key, type(parts[key][0]), feature).resolve(assembly)

    updated = {}
    motion = study.action in ("trace", "replay")
    try:
        if motion and "source" in links:
            updated["source"] = _source(study.source, site(links["source"]).frame)
        if motion and "plane" in links:
            face, p = site(links["plane"]), study.plane
            radius = face.radius_m if p.radius_m is None else p.radius_m
            if radius is None:
                raise ValueError("Enter an aperture radius for a site without a circular reference")
            updated["plane"] = replace(p, center_m=tuple(face.frame.position(p.center_m)),
                                       normal=tuple(face.frame.vector(p.normal)), radius_m=radius)
        if "gas" in links and study.gas.kind != "vacuum":
            updated["gas"] = _gas(study.gas, site(links["gas"]).frame)
        if study.action == "replay" and "capture" in links and study.replay.capture:
            box = study.replay.capture
            key = box["instance"]
            if links["capture"][0] != key:
                raise ValueError("Bind capture to a feature on its own instance")
            center = parts[key][1].local_position(site(links["capture"]).frame.translation_m)
            updated["replay"] = replace(study.replay, capture=dict(box, center_m=tuple(center+box["center_m"])))
        if "axial" in links and study.electric == "axial":
            if study.axial_z_m:
                raise ValueError("Specify plate faces or explicit axial positions, not both")
            updated["axial_z_m"] = _plates(assembly, links["axial"], study.axial_groups)
        if "probes" in links and study.points_m:
            updated["points_m"] = tuple(map(tuple, site(links["probes"]).frame.position(study.points_m)))
        if "stations" in links or "line" in links:
            if study.points_m:
                raise ValueError("Clear fixed probes before generating a path")
            if "stations" in links:
                key, fractions = links["stations"]
                points = [site((key, f)).frame.translation_m for f in fractions]
            else:
                start, end, count = links["line"]
                a, b = site(start).frame, site(end).frame
                if integer(count) < 2:
                    raise ValueError("Use at least two line probes")
                points = np.linspace(a.translation_m, b.translation_m, count)
            updated["points_m"] = tuple(map(tuple, points))
        if "bounds" in links:
            if links["bounds"] != "geometry":
                raise ValueError("Use geometry for bounds relative to the installed envelope")
            envelope = assembly.envelope_m
            if envelope is None:
                raise ValueError("Install physical geometry before binding the domain")
            updated["bounds_m"] = _expanded(*envelope, study.bounds_m)
        if "refinements" in links:
            result = []
            anchors = {tuple(name): (start, end) for name, start, end in links["refinements"]}
            if len(anchors) != len(links["refinements"]):
                raise ValueError("Choose each refinement only once")
            for name, box, pitch in study.accuracy["refinements"]:
                if tuple(name) not in anchors:
                    result.append((name, box, pitch))
                    continue
                x, y = (site(ref).frame.translation_m for ref in anchors.pop(tuple(name)))
                result.append((name, _expanded(np.minimum(x, y), np.maximum(x, y), box), pitch))
            if anchors:
                raise ValueError("A bound refinement no longer exists")
            updated["accuracy"] = dict(study.accuracy, refinements=tuple(result))
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Check installed study references: {exc}") from exc
    return replace(study, **updated, bindings={})
