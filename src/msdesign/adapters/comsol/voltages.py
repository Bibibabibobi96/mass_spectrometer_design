"""Offline parameter, variable, boundary and exact event inputs for a transient model."""

from dataclasses import dataclass

from ...fields.wiring import Channel
from ...physics.quantities import real64
from ..voltages import expressions


@dataclass(frozen=True)
class VoltageSettings:
    inputs: dict[Channel, str]
    parameters: dict[str, float]
    variables: dict[str, str]
    potentials: dict[str, str]
    events_s: tuple[float, ...]


def voltage_settings(table, nodes, *, epoch_s):
    """Map named groups to distinct potential nodes. Model time zero is epoch_s."""
    epoch = real64(epoch_s)
    table.require_channels(nodes)
    if (not nodes or any(type(tag) is not str or not tag.strip() for tag in nodes.values())
            or len(set(nodes.values())) != len(nodes)):
        raise ValueError("电势组须逐一对应模型边界节点")

    def choose(edge, before, after):
        return f"if(t/1[s]<({real64(edge-epoch)}),{before},{after})"

    names, parameters, inputs, outputs = expressions(table, math_prefix="", choose=choose)
    variables = {"ms_t": f"t/1[s]+({epoch})", **inputs}
    potentials = {nodes[k]: f"({value})*1[V]" for k, value in outputs.items()}
    events = tuple(real64(t-epoch) for t in table.breaks_s)
    if len(set(events)) != len(events):
        raise ValueError("模型时钟无法区分切换边沿")
    return VoltageSettings(names, parameters, variables, potentials, events)
