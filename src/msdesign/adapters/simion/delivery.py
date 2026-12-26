"""Single-array GEM and given electrical inputs. No workbench or field preparation."""

from importlib.resources import files

from ...geometry.electrodes import physical_name
from ...geometry.extent import Extent
from ...geometry.solids import Extrude, primitives
from .geometry import native_gem
from .grid import profiles, project_grid
from .inputs import _wire
from .voltages import voltage_settings


def project_inputs(geometry, *, drives, required_bores, origin_m, extent_m, pitch_m, ideal_grids,
                   surface, deflection_m, max_memory_bytes):
    """Use a node check for transparent grids, and chords only when the shape requires them."""
    if not ideal_grids and all(len(e.terminals) == 1 for _, e in geometry.members):
        return native_gem(geometry, origin_m=origin_m, extent_m=extent_m, pitch_m=pitch_m, surface=surface,
                          ideal_grids=(), deflection_m=deflection_m, required_bores=required_bores)
    domain = Extent(origin_m, tuple(a+b for a, b in zip(origin_m, extent_m, strict=True)))
    curved = any(isinstance(s, Extrude) for _, e in geometry.members for s in primitives(e.body.shape))
    return project_grid(geometry, domain=domain, drives=drives, required_bores=required_bores,
                        max_memory_bytes=max_memory_bytes, padding_m=max(pitch_m) if isinstance(pitch_m, tuple) else pitch_m,
                        pitch_m=pitch_m, surface=surface, ideal_grids=ideal_grids,
                        deflection_m=deflection_m if curved else None)


def write_inputs(directory, projection, drives=None, *, display_s=0., window_s=None):
    """Use a fresh staging directory. STL dependencies must already be local to the GEM."""
    gem = projection.gem
    for path, _ in getattr(projection, "files", ()):
        if path.parent != directory or f'stl("{path.name}")' not in gem:
            raise ValueError("Generate portable GEM alongside its verified STL files")
    groups = projection.groups
    rows = ["# SIMION input", "", "One array. Convert geometry.gem in this directory.",
            "No conversion, Refine or Fly was run. Verify grid coverage and workbench settings.",
            f"PA origin (m) {tuple(map(float, projection.origin_m))}", ""]
    gradients = profiles(gem)
    if gradients:
        if drives is None:
            raise ValueError("Graded GEM requires a complete voltage profile for delivery")
        rows[2] = ("Graded boundary. Do not refine geometry.gem directly. Run prepare.lua with "
                   "prepare_config.lua in this directory to create field.pa0 before Fast Adjust.")
    if drives is not None:
        projection.require_field_support()
        settings = voltage_settings(drives, groups, display_s=display_s, window_s=window_s)
        rows += [f"Fast Adjust at {display_s:.16g} s (V). Enter static values in the panel.",
                 "Dynamic entries are snapshots only. Check the program and event step controls.",
                 f"Requested interval (s) {window_s}", ""]
        if gradients:
            config = dict(gem="geometry.gem", raw="field.pa#", out="field.pa0", convergence=1e-7,
                          voltages=dict(settings.fast_adjust_v), profiles=gradients)
            (directory/"prepare_config.lua").write_text("return "+_wire(config)+"\n", encoding="ascii")
            (directory/"prepare.lua").write_bytes(files(__package__).joinpath("prepare.lua").read_bytes())
        if settings.program:
            helpers = (files(__package__).joinpath("voltage_helpers.lua").read_text(encoding="ascii")
                       if "sample_table(" in settings.program else "")
            program = "simion.workbench_program()\nlocal reset_edges\n" + helpers + "\n" + settings.program
            (directory/"drive.lua").write_text(program+"\n", encoding="ascii")
            rows += ["Load drive.lua for this PA only. Use absolute experiment time in microseconds.",
                     "Switch times (us) " + ", ".join(map(str, settings.breaks_us)), ""]
            rows.extend(f"- {parameter} = {physical_name(key)}" for key, parameter in settings.inputs.items())
    for key, i in groups.items():
        name = physical_name(key) if drives is None else drives.describe(key)
        value = "" if drives is None else f" = {settings.fast_adjust_v[i]:.17g} V"
        rows.append(f"- {i}  {name}{value}")
    (directory/"geometry.gem").write_text(gem, encoding="ascii")
    (directory/"README.md").write_text("\n".join(rows)+"\n", encoding="utf-8")
