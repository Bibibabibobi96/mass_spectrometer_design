"""Views of installed geometry and connections. No duplicate dimensions or electrical state."""
from collections.abc import Mapping

from PySide6 import QtCore as C, QtWidgets as W
import numpy as np

from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror
from msdesign.components.magnetic_deflector.sector import MagneticSector
from msdesign.components.electrostatic_deflector.sector import ElectricSector
from msdesign.components.multipole import Multipole
from msdesign.components.stripe_corrector.corrector import StripeCorrector
from msdesign.geometry.electrodes import physical_name
from msdesign.assemblies.assembly import datums, differences


def input_changes(current, other):
    def show(obj, path):
        for i, key in enumerate(path):
            if isinstance(obj, (tuple, Mapping)):
                obj = obj[key]
            elif key == "shared_design":
                return ", ".join(obj.uses(obj.extract(path[i+1])))
            else:
                obj = getattr(obj, key)
        if isinstance(obj, (tuple, Mapping, np.ndarray)):
            return f"{type(obj).__name__} ({len(obj)} entries)"
        return type(obj).__name__ if hasattr(obj, "__dataclass_fields__") else repr(obj)

    for field in ("design", "channels"):
        for path in differences(getattr(current, field), getattr(other, field), (field,)):
            left, right = show(current, path), show(other, path)
            label = "/".join(map(str, path))
            yield f"{label}    {left} -> {right}" if left != right else f"{label}    contents changed"


def installation_changes(before, after):
    """Compare resolved leaves so a moved follower is visible before Apply."""
    left, right = before.instances, after.instances
    for key, (part, pose) in right.items():
        if key not in left:
            yield "Added " + key
            continue
        original, old_pose = left[key]
        changed = next(differences(original, part), None) is not None
        if changed or pose != old_pose:
            yield ("Edited and moved " if changed and pose != old_pose else
                   "Edited " if changed else "Moved ") + key
    for key in left:
        if key not in right:
            yield "Removed " + key


def installed_rows(assembly, path):
    """Derived values belong to the resolved design. Always read them back from the installed parts."""
    for key, (part, pose) in assembly.instances.items():
        if path and key != path and not key.startswith(path + "/"):
            continue
        if isinstance(part, StripeCorrector):
            yield key, "Opening", part.gap_m
            yield key, "Wall per side", part.plate_thickness_m
        if isinstance(part, PlanarGridlessMirror):
            for name, plate in part.plates:
                aperture = plate.opening(part.common_width_m)
                if aperture:
                    yield key, name + " slot", aperture
        if isinstance(part, Multipole):
            yield key, "Min / max station", (part.start_m, part.stop_m)
            radii = (part.section(part.start_m)[1], part.section(part.stop_m)[1])
            if None not in radii:
                yield key, "Nominal end radii", radii
        for name, frame in datums(part).items():
            yield key, name + " XYZ", pose.position(frame.translation_m)


def dimensions(assembly, path):
    for key, title, value in installed_rows(assembly, path):
        mm = "  ".join(f"{v*1000:.10g}" for v in np.atleast_1d(value))
        yield f"{key}    {title}    {mm} mm"


def index_tree(tree, mode, doc, circuit):
    tree.clear()
    if not doc.design or mode == "Assembly":
        return
    sections = {}

    def add(title, label, keys, drives=(), path=None):
        if title not in sections:
            sections[title] = W.QTreeWidgetItem(tree, [title])
        node = W.QTreeWidgetItem(sections[title], [label])
        node.setToolTip(0, label)
        node.setData(0, C.Qt.UserRole, (keys, drives, path))

    if mode == "Electrical":
        for i, title in ((2, "Power supplies"), (1, "Potential groups")):
            table = circuit.tables[i]
            for j in range(table.topLevelItemCount()):
                row = table.topLevelItem(j)
                add(title, row.text(0), *row.data(0, C.Qt.UserRole))
        if not sections:
            W.QTreeWidgetItem(tree, ["No electrical mapping"])
    else:
        a = doc.assembly
        members = {path: set() for path in a.instances}
        for path, body in a.body_members:
            key = path, body.name
            kind = "Electrodes" if key in circuit.groups else (
                "Mechanical" if key in a.mechanical_keys else "Physical bodies")
            add(kind, physical_name(key), {key})
            members[path].add(key)
        for g in a.ideal_grids:
            add("Ideal grids", physical_name(g.plane.key), {g.plane.key})
        for path, (part, _) in a.instances.items():
            for frame in datums(part):
                add("Reference frames", physical_name((path, frame)), members[path], path=path)
            if isinstance(part, (Multipole, StripeCorrector, MagneticSector, ElectricSector)) or hasattr(part, "path"):
                add("Design curves", path, members[path], path=path)
    tree.expandToDepth(0)


def filter_index(tree, needle):
    for i in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(i)
        visible = False
        for j in range(group.childCount()):
            row = group.child(j)
            match = needle in row.text(0).lower() or needle in group.text(0).lower()
            row.setHidden(not match)
            visible |= match
        group.setHidden(not visible and bool(group.childCount()))
