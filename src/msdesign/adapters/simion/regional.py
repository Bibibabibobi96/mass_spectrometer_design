"""Select local windows by input priority, parent last."""

from pathlib import Path

import numpy as np

from ...physics.quantities import array64
from ..desktop import file_stamp
from .inputs import _resource, _wire, _write, array_header, potential_nodes


def response_settings_v(weights, *, settings_v=None):
    """Fast-adjust settings for a family of 10 kV-normalized full responses."""
    weights = array64(weights)
    if weights.ndim != 1 or len(weights) < 2:
        raise ValueError("Response family needs baseline and endpoints")
    mapped = array64(10000.*weights)
    if settings_v is not None:
        supplied = array64(settings_v)
        if supplied.shape != mapped.shape or not np.allclose(mapped, supplied, rtol=0, atol=1e-8):
            raise ValueError("native response settings disagree with electrode voltages")
    return tuple(map(float, mapped))


def potential_block(path, center_zyx, radius):
    """Read a uniform vacuum subdomain from a SIMION -2 3D x-symmetric PA."""
    indices = [np.arange(c-radius,c+radius+1) for c in center_zyx]
    indices[2] = abs(indices[2])
    block, pitch = potential_nodes(path, np.ix_(*indices), mirror_x=True)
    if not pitch[0] == pitch[1] == pitch[2]:
        raise ValueError("Expected uniform scalar PA")
    return block, pitch[0]


def stage_regions(work, regions, variables, evidence):
    if not regions or "box" in regions[-1]:
        raise ValueError("Missing parent domain")
    validate_region_grids(regions)
    _resource(work, "regional.lua")
    layout, settings, paths = [], [], {}
    evidence["regional_inputs"] = {}
    for i, region in enumerate(regions, 1):
        row = dict(region)
        volts = row.pop("volts", ())
        for key in ("path", "boundary"):
            if key not in row:
                continue
            src = Path(row[key]).resolve()
            parts = [src]
            if key == "path" and len(volts):
                parts.extend(src.with_suffix(f".pa{j+1}") for j in range(len(volts)))
            surface = src.with_suffix(".pa-surf")
            if surface.is_file():
                parts.append(surface)
            for part in parts:
                evidence["regional_inputs"][f"r{i}_{key}"+part.suffix] = [str(part), file_stamp(part)]
            row[key] = f"r{i}_{key}"+src.suffix
            paths[row[key]] = str(src)
        if len(volts):
            keys = [f"region{i}_response{j}_v" for j in range(1, len(volts)+1)]
            variables.update(zip(keys, volts, strict=True))
            settings.append(f"    regions[{i}].volts = {{" + ",".join("_"+key for key in keys) + "}")
        layout.append(row)
    _write(work/"regions.lua", "return "+_wire(layout)+",\n"+_wire(paths)+"\n")
    return "\n".join(settings)


def region_paths(region):
    """Use one PA family for identity, grid validation and Fly."""
    path = Path(region["path"])
    if path.suffix == ".pa" and not {"volts", "boundary"}.intersection(region):
        return (path,)
    volts = region.get("volts")
    if (path.suffix != ".pa0" or not region.get("boundary") or volts is None
            or array64(volts).ndim != 1 or not len(volts)):
        raise ValueError("Region requires scalar PA or PA0 with response voltages and boundary PA")
    return (path, Path(region["boundary"]),
            *(path.with_suffix(f".pa{i}") for i in range(1, len(volts)+1)))


def validate_region_grids(regions):
    """Check declared PA node counts and unscaled millimeter pitch before launching Fly."""
    for region in regions:
        for path in region_paths(region):
            array_header(path, region["size"], region["pitch"])


def region_files(directory, grid, *, boundary_dir=None, voltages=None):
    """Map numbered scalar PAs or an adjustable family, windows before background."""
    result = []
    for i in (*range(1, len(grid)), 0):
        origin, pitch, size, box = grid[i]
        region = dict(origin=origin, pitch=pitch, size=size)
        if box:
            region["box"] = box
        if boundary_dir is not None:
            name = f"window_{i-1}" if i else "parent"
            region.update(path=directory/(name+".pa0"), volts=voltages,
                          boundary=boundary_dir/f"{i}.pa")
        else:
            region["path"] = directory/f"{i}.pa"
        result.append(region)
    return result
