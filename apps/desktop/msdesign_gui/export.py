"""Publish exactly one offline delivery from the selected immutable design."""
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from msdesign.adapters.cadquery.step import cold_read, export_step, export_stl
from msdesign.adapters.comsol.delivery import write_inputs as comsol_inputs
from msdesign.adapters.simion.delivery import project_inputs, write_inputs as simion_inputs
from msdesign.adapters.simion.geometry import stl_gem


def _digest(path):
    # Freshly exported STL, never a managed research file.
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def deliver(doc, destination, kind, *, sources=None, physical=False, mode="assembly",
            pitch_m=None, origin_m=None, extent_m=None, surface="none", deflection_m=None,
            angle_rad=.12, window_s=None, include_drives=True, java=False, selected=None,
            max_memory_bytes=512*1024**2):
    path = Path(destination).absolute()
    if path.exists():
        raise FileExistsError("Choose a new file or directory")
    assembly = doc.assembly
    if physical and kind != "STEP":
        raise ValueError("Mechanical parts can only be sent to mechanical CAD")
    grids = assembly.ideal_grids
    if physical:
        geometry = assembly.solids("Instrument")
    elif kind == "STEP":
        geometry = assembly.layout("Instrument").electrode_geometry
    else:
        geometry, _, _, _ = doc.electrical()
    if selected is not None:
        if kind != "STEP":
            raise ValueError("Only STEP supports a selection")
        installed = {(k, body.name) for k, body in assembly.body_members}
        if not selected or not set(selected) <= installed:
            raise ValueError("Select physical bodies only. Ideal grids cannot be exported to STEP.")
        members = tuple((k, body) for k, body in geometry.members
                        if (k, body.name if physical else body.body.name) in selected)
        if len(members) != len(selected):
            raise ValueError("Choose physical solids to include mechanical parts")
        geometry = replace(geometry, members=members)
    drives = doc.table() if kind != "STEP" and include_drives else None
    if drives is not None and (window_s is None or window_s[0] >= window_s[1]):
        raise ValueError("Give an explicit time interval for electrical export")
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp)/path.name
        if kind in ("COMSOL", "STEP"):
            geometry_mode = ("parts" if mode == "parts" else "package") if kind == "COMSOL" else mode
            export_step(geometry, target, mode=geometry_mode, sources=sources)
            cold_read(target, geometry, sources=sources)
            if kind == "COMSOL":
                comsol_inputs(target, geometry, grids, drives, epoch_s=window_s[0] if window_s else 0.,
                              window_s=window_s, java=java)
        elif kind in ("SIMION", "SIMION + STL"):
            opts = dict(pitch_m=pitch_m, surface=surface, ideal_grids=grids, deflection_m=deflection_m)
            if kind == "SIMION + STL":
                if grids:
                    raise ValueError("STL cannot carry ideal grids")
                export_stl(geometry, target, sources=sources, deflection_m=deflection_m, angle_rad=angle_rad)
                gem = stl_gem(geometry, target, identify=_digest, portable=True, angle_rad=angle_rad,
                              origin_m=origin_m, extent_m=extent_m, **opts)
            else:
                target.mkdir()
                gem = project_inputs(geometry, drives=drives, required_bores=assembly.required_bores,
                                     max_memory_bytes=max_memory_bytes, origin_m=origin_m, extent_m=extent_m, **opts)
            simion_inputs(target, gem, drives, display_s=window_s[0] if window_s else 0., window_s=window_s)
            if (target/"geometry.gem").read_text(encoding="ascii") != gem.gem:
                raise ValueError("Written GEM differs from projection")
        else:
            raise ValueError("Unknown offline export")
        target.rename(path)
    return path
