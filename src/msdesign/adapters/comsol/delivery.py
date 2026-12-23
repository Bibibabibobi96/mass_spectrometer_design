"""Text inputs for the desktop, independent of an installation or a physics study."""

from importlib.resources import files

from ...geometry.electrodes import physical_name, potential_groups
from .geometry import projection
from .properties import write_settings
from .voltages import boundary_expression, voltage_settings


def write_inputs(directory, electrodes, grids, drives=None, *, epoch_s=0., window_s=None, java=False):
    """Add electrical definitions beside a verified STEP package. Never invent native face IDs."""
    groups = potential_groups(electrodes.members, grids)
    nodes = {key: f"ms_V{i}" for i, key in enumerate(groups, 1)}
    rows = ["# COMSOL input", "", "Import assembly.step in mm. Match bodies using geometry.json.",
            "Create named selections after finalizing the geometry. Check all boundaries.",
            "This package has no mesh, physics selections, study or solution.", ""]
    if java:
        settings, _ = projection(electrodes, ideal_grids=grids)
        if any(k.endswith(".file") for k in settings):
            raise ValueError("Use the STEP package for externally sourced solids")
        build = directory/"java"
        build.mkdir()
        write_settings(build, dict(settings, operation="geometry-build"))
        source = files(__package__).joinpath("GeometryRun.java")
        (build/"GeometryRun.java").write_bytes(source.read_bytes())
        rows += ["Alternatively use a copy of java/ as the working directory for GeometryRun.java.",
                 "This builds geometry only and writes its own geometry.json. Do not also import STEP.",
                 "Native validation pending.", ""]
    for g in grids:
        p = g.plane
        rows.append(f"- Ideal grid {physical_name(p.key)} on {physical_name((p.instance, g.group))} "
                    f"(not in STEP). Center (m) {tuple(p.center_m)}, "
                    f"local axes as columns {g.placement.rotation.tolist()}, "
                    f"radius (m) {p.radius_m}, half widths (m) {p.half_widths_m}")
    for instance, e in electrodes.members:
        if len(e.terminals) > 1:
            expression = boundary_expression(e, *(nodes[instance, k] for k in e.terminals))
            rows.append(f"- {physical_name((instance, e.body.name))} all exterior faces, including bores. "
                        f"Use the full spatial potential {expression}")
    if drives is None:
        rows.extend(f"- Supply {name} for {physical_name(key)}" for key, name in nodes.items())
    else:
        plan = voltage_settings(drives, nodes, epoch_s=epoch_s, window_s=window_s)

        def table(name, items):
            with (directory/name).open("x", encoding="ascii") as output:
                output.writelines(f"{k}\t{v}\n" for k, v in items)

        if plan.parameters:
            table("parameters.txt", plan.parameters.items())
        table("variables.txt", (plan.variables | plan.potentials).items())
        rows += ["", "Load parameters (if present) then component variables. Inputs use SI numbers.",
                 "Use a time-dependent context for t. Set Electric Potential to each listed variable.",
                 f"Experiment time at t=0 (s) {epoch_s}. Validated input window (s) {window_s}.",
                 f"Switch times in model seconds {plan.events_s}", ""]
        for name, points in plan.tables.items():
            table(name+".txt", points)
            rows.append(f"- Interpolation {name} from {name}.txt, linear, constant extrapolation")
        rows.extend(f"- {name} = {physical_name(key)}" for key, name in plan.inputs.items())
        rows.extend(f"- {name}  {drives.describe(key)}" for key, name in nodes.items())
    (directory/"README.md").write_text("\n".join(rows)+"\n", encoding="utf-8")
