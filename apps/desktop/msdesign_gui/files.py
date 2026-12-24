"""Explicit revision, selection and offline delivery dialogs."""
from pathlib import Path
import numpy as np
from PySide6 import QtWidgets as W
from msdesign.adapters.cadquery.queries import bounds_m
from msdesign.adapters.desktop import file_stamp
from msdesign.model_io import inspect_model, pin

from .document import Document
from .editors import choice, form, numbers, scaled

MODELS = "MSDesign (*.msd.json *.msd.zip)"


def bind_step(bindings, source, path):
    if not source or "/" in source or "\\" in source or ":" in source:
        raise ValueError("Choose a portable source name without a path")
    before = file_stamp(path)
    digest = pin(path, name=source, revision="STEP").sha256
    if file_stamp(path) != before:
        raise ValueError("STEP changed while binding")
    bindings[source, digest] = path, before
    return digest


def verified_paths(bindings, doc):
    paths = {}
    for member in doc.references():
        key = member.source_id, member.version
        if key not in bindings:
            raise ValueError(f"Reconnect STEP source {key[0]} ({key[1]})")
        path, before = bindings[key]
        if file_stamp(path) != before:
            raise ValueError(f"STEP source changed. Reconnect {key[0]}")
        paths[key] = path
    return paths


def open_document(parent, path=None):
    if not path:
        raw = W.QFileDialog.getOpenFileName(parent, "Open a model", "", MODELS)[0]
        if not raw:
            return None
        path = Path(raw)
    directory = inspect_model(path)
    items = directory.items
    if None in items:
        return Document.selected(directory), path
    supplies = {"drive_table", "partial_drives"}
    designs = {f"{k}  /  {v}": k for k, (v, _) in items.items() if v and v != "resource" and v not in supplies}
    drives = {f"{k}  /  {v}": k for k, (v, _) in items.items() if v in supplies}
    if not designs:
        raise ValueError("No editable design in the selected document")
    listing = W.QLabel(", ".join(items))
    listing.setWordWrap(True)
    result = form(parent, "Open selected items",
                  [("Design", choice(list(designs))), ("Supplies", choice([*drives, "Without drives"])),
                   ("Original kept", listing)],
                  lambda d, w, _: Document.selected(directory, designs[d], drives.get(w)))
    return (result, path) if result else None


def save_document(parent, doc, scope):
    if doc.references() and W.QMessageBox.question(
            parent, "External STEP dependencies",
            "This model references external STEP. Send the original STEP files separately. Continue?") != W.QMessageBox.Yes:
        return
    path = W.QFileDialog.getSaveFileName(parent, "Save a new revision", "",
                                         "MSDesign model (*.msd.json);;MSDesign package (*.msd.zip)")
    if path[0]:
        p = Path(path[0])
        if not p.name.lower().endswith((".msd.json", ".msd.zip")):
            p = p.with_name(p.name + (".msd.zip" if "zip" in path[1] else ".msd.json"))
        doc.save(p, scope=scope)
        return p


def export_options(parent, kind, solids, start, end, selected, grids):
    rows = []
    step = kind == "STEP"
    if step:
        rows = [("Output", choice(["assembly", "package", "parts"])),
                ("Scope", choice(["All physical solids", "Electrode bodies"])),
                ("Instances", choice(["Entire design", f"Selection only ({len(selected)})"]))]
    else:
        rows = [("Content", choice(["Geometry and drives", "Geometry only"])),
                ("Start / end (us)", f"{start} {end}")]
        if kind == "COMSOL":
            rows += [("Additional geometry Java", W.QCheckBox()), ("Individual STEP files", W.QCheckBox())]
        else:
            if not solids:
                raise ValueError("Wait for the CAD preview first")
            bounds = [bounds_m(s) for s in solids.values()] + [g.bounds_m for g in grids]
            low, high = np.stack(bounds).transpose(1, 0, 2)*1000
            origin, stop = np.floor(low.min(axis=0))-2, np.ceil(high.max(axis=0))+2
            rows += [("Origin XYZ (mm)", " ".join(map(str, origin))),
                     ("Extent XYZ (mm)", " ".join(map(str, stop-origin))),
                     ("Pitch, one or XYZ (mm)", "0.5 0.5 0.25" if grids else "0.25"),
                     ("Surface", choice(["none"] if grids else ["none", "fractional"])),
                     ("Curve tolerance (mm)", .01)]
            if grids:
                rows.append(("Grid check budget (MiB)", 512))

    def options(mode, scope, *rest):
        if step:
            return dict(mode=mode, physical=scope == "All physical solids",
                        selected=None if rest[0] == "Entire design" else frozenset(selected))
        result = dict(include_drives=mode == "Geometry and drives", window_s=numbers(scope, 2, 1e-6))
        if kind == "COMSOL":
            result.update(java=rest[0], mode="parts" if rest[1] else "package")
        else:
            origin, extent, pitch, surface, distance, *memory = rest
            if memory:
                result["max_memory_bytes"] = int(memory[0])*1024**2
            steps = (numbers(pitch, 3, .001) if len(pitch.replace(",", " ").split()) != 1
                     else scaled(pitch, .001))
            result.update(origin_m=numbers(origin, 3, .001), extent_m=numbers(extent, 3, .001),
                          pitch_m=steps, surface=surface, deflection_m=scaled(distance, .001))
        return result

    opts = form(parent, f"{kind}   /   offline inputs only", rows, options)
    if not opts:
        return
    if opts.get("mode") == "assembly":
        path = W.QFileDialog.getSaveFileName(parent, "New STEP file", "", "STEP (*.step *.stp)")[0]
    else:
        path = W.QFileDialog.getSaveFileName(parent, "Name a NEW output folder", "", "Folder name (*)")[0]
    if path:
        return Path(path), opts
