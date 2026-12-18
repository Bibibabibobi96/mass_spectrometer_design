"""Offline Fast Adjust settings and dynamic workbench fragments for one mapped PA."""

from dataclasses import dataclass

from ...fields.drive import StaticDrive
from ...fields.wiring import Channel
from ...physics.quantities import real64
from ..voltages import expressions
from .geometry import numbered_voltages
from .inputs import _number, _wire


@dataclass(frozen=True)
class VoltageSettings:
    fast_adjust_v: dict[int, float]
    inputs: dict[Channel, str]
    breaks_us: tuple[float, ...]
    program: str


def voltage_settings(table, groups, *, display_s):
    """Prepare a preview, not a Fly request. Static groups remain entirely in Fast Adjust."""
    panel = numbered_voltages(groups, table.voltages_v(display_s))
    dynamic = {key for key, d in table.channels.items() if type(d) is not StaticDrive}
    if not dynamic:
        return VoltageSettings(panel, {}, (), "")
    if table.wiring is not None:
        dynamic = {k for k, row in table.wiring.items() if dynamic.intersection(row.gains)}

    def choose(edge, before, after):
        return f"((ion_time_of_flight<{_number(edge*1e6)}) and ({before}) or ({after}))"

    names, parameters, inputs, outputs = expressions(table, math_prefix="math.", choose=choose, groups=dynamic)
    edges = tuple(real64(x*1e6) for x in table.breaks_s)
    if len(set(edges)) != len(edges):
        raise ValueError("微秒时钟无法区分切换边沿")
    lines = [f"adjustable {k} = {_number(v)}" for k, v in parameters.items()]
    lines += ["function segment.fast_adjust()", "  local ms_t = ion_time_of_flight*1e-6"]
    lines.extend(f"  local {key} = {value}" for key, value in inputs.items())
    lines.extend(f"  adj_elect{groups[k]:02d} = {outputs[k]}" for k in sorted(dynamic))
    lines.append("end")
    if edges:
        lines += [f"local edges = {_wire(edges)}", "function segment.tstep_adjust()",
                  "  for _, edge in ipairs(edges) do",
                  "    if edge > ion_time_of_flight then",
                  "      ion_time_step = math.min(ion_time_step, edge-ion_time_of_flight)",
                  "      break", "    end", "  end", "end"]
    return VoltageSettings(panel, names, edges, "\n".join(lines))
