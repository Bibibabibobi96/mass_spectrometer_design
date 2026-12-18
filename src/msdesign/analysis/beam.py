"""使用固定母群的权重计算传输率和终态分布。"""

from collections import defaultdict
from typing import NamedTuple

import numpy as np

from ..tracing.terminal import Attribution, BoundaryKind, Loss, ParticleStatus, StopReason
from .population import EventTotals, Tally, event_totals, tally


class TerminalCount(NamedTuple):
    status: ParticleStatus
    reason: StopReason
    loss: Loss | None
    kind: BoundaryKind | None
    target: tuple[str, str] | None
    basis: Attribution | None
    reflected: bool
    count: int
    weight: float


def terminal_counts(obs):
    """One contribution per birth. A reflected or departed particle can still be active."""
    groups = defaultdict(list)
    for end, weight in zip(obs.ends, obs.source.weight, strict=True):
        groups[end.outcome].append(weight)
    return tuple(TerminalCount(*key, *tally(np.asarray(values))) for key, values in groups.items())


def arrival_totals(source, obs) -> EventTotals:
    """One selected plane and direction, with the original denominator and all repeats."""
    obs.require_recorded_window()
    obs.source.require_same_births(source)
    obs.event_scope()
    return event_totals(source, parent_rows=obs.parent_rows)


def transmission(source, obs) -> float:
    """Weighted arrival fraction over the complete recorded observation window."""
    fraction = arrival_totals(source, obs).parent_fraction
    if fraction is None:
        raise ValueError("传输率不可计算：母群为空或总权重为零")
    return fraction


def final_transmission(source, obs) -> float:
    """Weighted eventual arrival fraction when every positive-weight outcome is known."""
    fraction = transmission(source, obs)
    # A stop at another plane, domain exit or contact alone cannot rule out arrival.
    unresolved = source.weight > 0
    unresolved[obs.parent_rows] = False
    for i in np.flatnonzero(unresolved):
        if obs.ends[i].loss is None:
            raise ValueError(f"最终传输率不可计算：仍有粒子结局未知，例如 ID {source.particle_id[i]} "
                             f"未见目标事件，终止标记为 {obs.ends[i].reason.value}")
    return fraction


class Stage(NamedTuple):
    plane: tuple[str, str]
    direction: int
    crossing: int
    population: Tally
    entered: Tally
    arrived: Tally

    @property
    def cumulative_fraction(self):
        return self.arrived.weight_ratio_to(self.population)

    @property
    def conditional_fraction(self):
        return self.arrived.weight_ratio_to(self.entered)


def ordered_arrivals(source, observation, selections) -> tuple[Stage, ...]:
    """Successive, nested crossings of one continuous flight. No joining of independent runs."""
    observation.require_recorded_window()
    observation.source.require_same_births(source)
    source.require_population()
    population = entered = tally(source.weight)
    last = source.time_s
    stages = []
    seen = set()
    for selection in selections:
        selected = observation.select(**selection)
        plane, direction, crossing = selected.event_scope()
        key = plane.key, direction, crossing
        if crossing is None or key in seen:
            raise ValueError("沿程统计须指定过面序号，不能重复同一事件")
        seen.add(key)
        rows = selected.parent_rows
        if not np.all(selected.time_s >= last[rows]):
            raise ValueError("缺少上游事件或时序反向")
        last = np.full_like(last, np.nan)
        last[rows] = selected.time_s
        arrived = tally(source.weight[rows])
        stages.append(Stage(*key, population, entered, arrived))
        entered = arrived
    return tuple(stages)

