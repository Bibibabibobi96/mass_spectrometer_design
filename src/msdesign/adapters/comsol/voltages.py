"""Offline parameter, variable, boundary and exact event inputs for a transient model."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ...fields.wiring import Channel
from ...physics.quantities import real64
from ..voltages import expressions


@dataclass(frozen=True)
class VoltageSettings:
    inputs: Mapping[Channel, str]
    parameters: Mapping[str, float]
    variables: Mapping[str, str]
    potentials: Mapping[str, str]
    tables: Mapping[str, tuple[tuple[float, float], ...]]
    events_s: tuple[float, ...]


def voltage_settings(table, nodes, *, epoch_s, window_s=None):
    """Map named groups to distinct potential nodes. Model time zero is epoch_s."""
    epoch = real64(epoch_s)
    table.require_channels(nodes)
    if (not nodes or any(type(tag) is not str or not tag.strip() for tag in nodes.values())
            or len(set(nodes.values())) != len(nodes)):
        raise ValueError("Map each potential group to one boundary node")

    def choose(edge, before, after, *, inclusive=False, fixed=False):
        op = "<=" if inclusive else "<"
        return f"if(t/1[s]{op}({real64(edge-epoch)}),{before},{after})"

    tables = {}

    def sampled(d, name):
        x = d.breaks_s
        n = len(d.samples)-1
        tables[name] = tuple((real64(t-epoch), float(y)) for t, y in zip(x, d.samples))

        def part(i, j):
            if j-i == 1:
                if d.interpolation == "hold" or i == len(x)-1:
                    k = n if i == len(x)-1 else i % n
                    return f"{name}({x[k]-epoch})"
                return f"{name}(t/1[s]-({x[i*n]-x[0]}))"
            mid = (i+j)//2
            edge = x[mid if d.interpolation == "hold" else mid*n]
            return choose(edge, part(i, mid), part(mid, j))

        return part(0, len(x) if d.interpolation == "hold" else d.periods)

    names, parameters, inputs, outputs = expressions(table, groups=nodes, math_prefix="", choose=choose,
                                                   sampled=sampled, window_s=window_s)
    variables = {"ms_t": f"t/1[s]+({epoch})", **inputs}
    potentials = {nodes[k]: f"({value})*1[V]" for k, value in outputs.items()}
    events = tuple(real64(t-epoch) for t in table.breaks_s)
    if len(set(events)) != len(events):
        raise ValueError("Model clock cannot resolve switch edges")
    return VoltageSettings(MappingProxyType(names), MappingProxyType(parameters), MappingProxyType(variables),
                           MappingProxyType(potentials), MappingProxyType(tables), events)


def boundary_expression(electrode, front, back):
    """One boundary expression in lab metres, including the outer rim and bore."""
    profile = electrode.group
    axis, offset = profile.depth(electrode.body)
    depth = "(" + str(offset) + "".join(
        f"+({v})*{k}/1[m]" for k, v in zip("xyz", axis) if v) + ")"
    # Each normalized interval contributes a clamped linear ramp.
    f = "+".join(f"({b-a})*min(1,max(0,({depth}-({x}))/({y-x})))"
                 for (x, a), (y, b) in zip(profile.fractions, profile.fractions[1:]) if b > a)
    return f"({front})+(({back})-({front}))*({f})"
