"""Operations on a free installation. Generated internals stay with their owning design."""
from dataclasses import replace
import json
from math import degrees, radians
from PySide6 import QtWidgets as W
from msdesign.assemblies.assembly import Alignment, Assembly, Mount, datums
from msdesign.components.part.part import Part
from msdesign.geometry.electrodes import Body
from msdesign.geometry.placement import Placement
from msdesign.geometry.solids import Boolean, ExactSolid, Moved
from msdesign.model_io.model import document, restore

from .editors import choice, edit, form, numbers, pose_dialog, scaled
from .examples import SHAPES, shape_example


def owner(design, path):
    consumed = []
    for key in path.split("/") if path else ():
        if not isinstance(design, Assembly):
            break
        design = design.extract(key)
        consumed.append(key)
    return "/".join(consumed), design


def new_mount(parent, doc, part, title="Add instance"):
    keys = set(doc.assembly.installed) if doc.design is not None else set()
    index = 1
    while f"unit{index}" in keys:
        index += 1
    return form(parent, title, [("Instance", f"unit{index}"), ("X Y Z (mm)", "0 0 0")],
                lambda k, xyz: doc.insert(Mount(k, part, Placement(translation_m=numbers(xyz, 3, .001)))))


def change_mount(parent, doc, path, operation):
    if not path:
        raise ValueError("Select an installed instance in a free assembly")
    prefix, _, key = path.rpartition("/")
    a = owner(doc.design, prefix)[1]
    mounts = list(a.mounts)
    i = next(i for i, m in enumerate(mounts) if m.name == key)
    m = mounts[i]
    if operation in ("Linked copy", "Independent copy"):
        part = m.part if operation == "Linked copy" else restore(document(m.part))
        return new_mount(parent, doc, part, operation + " at instrument root")
    if operation == "Remove":
        mounts.pop(i)
        if not mounts and not prefix and not doc.channels:
            return type(doc)(None)
    else:
        if operation == "Align":
            targets = {f"{s.name}/{ref}": (s.name, ref) for s in mounts[:i] for ref in datums(s.part)}
            local = list(datums(m.part))
            if not targets or not local:
                raise ValueError("Need available datums on this instance and an earlier sibling")
            old = m.placement if isinstance(m.placement, Alignment) else None
            target, source = choice(list(targets)), choice(local)
            if old:
                target.setCurrentText(old.relative_to+"/"+old.reference)
                source.setCurrentText(old.local)
            pose = form(parent, "Follow a reference frame",
                        [("Earlier instance / datum", target), ("Moving datum", source),
                         ("Axial gap (mm)", old.gap_m*1000 if old else 0),
                         ("Local U V (mm)", " ".join(str(x*1000) for x in old.lateral_m) if old else "0 0"),
                         ("Roll (deg)", degrees(old.roll_rad) if old else 0)],
                        lambda ref, own, gap, uv, roll: Alignment(*targets[ref], own, scaled(gap, .001),
                                                                  numbers(uv, 2, .001), radians(float(roll))))
        elif operation == "Rename":
            value, ok = W.QInputDialog.getText(parent, operation, "Local identity", text=m.name)
            if not ok:
                return
            m = replace(m, name=value)
            pose = m.placement
        else:
            pose = a.installed[key].placement
            if operation == "Move":
                if isinstance(m.placement, Alignment):
                    raise ValueError("Freeze the alignment first or edit its gap and roll")
                pose = pose_dialog(parent, pose)
        if pose is None:
            return
        mounts[i] = replace(m, placement=pose)
    return doc.replace_part(prefix, replace(a, mounts=tuple(mounts)))


def edit_side(parent, analyzer):
    if not hasattr(analyzer, "edit_plate"):
        raise ValueError("Select a parametric dual stripe analyzer")
    which = choice(["positive", "negative"])
    keys = choice([])

    def side():
        return (analyzer.negative if which.currentIndex() and analyzer.negative is not None
                else analyzer.optics.mirror)

    def refresh():
        keys.clear()
        keys.addItems([k for k, _ in side().plates])

    which.currentIndexChanged.connect(refresh)
    refresh()
    selection = form(parent, "Detach and edit one mirror", [("Side", which), ("Plate", keys)],
                     lambda s, k: (s, k, dict(side().plates)[k]))
    if selection:
        s, k, plate = selection
        changed = edit(parent, f"{s} / {k}", plate)
        if changed:
            return analyzer.edit_plate(s, k, **vars(changed))


def boolean_part(parent, part):
    if not isinstance(part, Part):
        raise ValueError("Select a free part")
    values = form(parent, "Boolean operation", [("Base", choice([b.name for b in part.bodies])),
                  ("Operation", choice(["difference", "union", "intersection"])),
                  ("Tool", choice(list(SHAPES)))], lambda *args: args)
    if values:
        key, operation, tool = values
        body = edit(parent, "Tool dimensions and local transform", shape_example(tool).bodies[0])
        if body:
            tool = Moved(body.shape, body.placement)
            return replace(part, bodies=tuple(replace(b, shape=Boolean(operation, b.shape, (tool,)))
                                              if b.name == key else b for b in part.bodies))


def step_part(parent, source_id, digest, labels):
    return form(parent, "Reference an external STEP member",
                [("Member", choice(labels)), ("Body name", "metal"), ("Group (blank for mechanical)", "bias")],
                lambda label, body, group: Part((Body(body, ExactSolid(source_id, digest, label)),),
                                                mechanical=not group, group=group or None))


def terminals(parent, part):
    if not isinstance(part, Part):
        raise ValueError("Select a free part. For a named component edit its design inputs.")
    modes = ["Mechanical", "Unassigned", "Direct", "Fixed voltage", "Linear combination"]
    mode = choice(modes)
    mode.setCurrentIndex(0 if part.mechanical else 1 if not part.group else
                         2 if part.gains is None else 4 if part.gains else 3)

    def apply(kind, group, offset, gains):
        if kind in modes[:2]:
            return Part(part.bodies, mechanical=kind == modes[0])
        values = None
        if kind == modes[3]:
            values = ()
        elif kind == modes[4]:
            values = json.loads(gains)
            if not isinstance(values, list) or not values:
                raise ValueError("Enter at least one [supply, gain] pair")
        return Part(part.bodies, group=group, gains=values, offset_v=float(offset))

    return form(parent, "Free part   /   fixed connections",
                [("Connection", mode), ("Potential group", part.group or "bias"), ("Offset (V)", part.offset_v),
                 ("Supply and gain pairs", json.dumps(part.gains or [["bias", 1.], ["trim", -1.]]))], apply)
