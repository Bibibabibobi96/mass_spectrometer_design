"""Split only independent trajectories in prescribed environments, never collective solvers."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from itertools import chain
from types import MappingProxyType

import numpy as np

from ...particles.provenance import validate_production
from ...physics.quantities import boolean, integer
from ..motion import MotionOrigin
from ..observations import Observation
from .cascade import trace_cascade
from .field import trace_field


@dataclass(frozen=True)
class Prescribed:
    """A repeatable conditions factory for independent flights in externally prescribed fields."""
    make_conditions: object
    cascade: bool = False

    def conditions(self):
        conditions = dict(self.make_conditions())
        if conditions.get("resume") is not None:
            raise ValueError("Integrator continuation belongs to the original population")
        for name in ("planes", "boundaries", "stop_on"):
            if conditions.get(name) is not None:
                conditions[name] = tuple(conditions[name])
        return conditions

    def flight(self, source, conditions, times):
        if boolean(self.cascade):
            if times is not None:
                raise ValueError("Descendant sampling requires actual birth identities")
            return trace_cascade(source, **conditions)
        return trace_field(source, sample_times_s=times, **conditions)

    def __call__(self):
        """Build providers once per worker. Keep them and mapping proxies off the wire."""
        options = self.conditions()
        gas = options.get("collisions")

        def run(item):
            source, times = item
            result = self.flight(replace(source), options, times)
            parts = []
            for trace in result if self.cascade else (result,):
                log = trace.collisions
                if log is not None:
                    log = replace(log, counts=dict(log.counts), pending=dict(log.pending), conditions=None)
                    trace = replace(trace, collisions=log, _environment=())
                parts.append(trace)
            return (gas.random_stream if gas is not None else None), parts
        return run

    def assemble(self, source, groups):
        """Stop admitting batches as soon as the global product bound is exceeded."""
        options, remaining, rows = {}, None, []
        for start, (stream, traces) in groups:
            if not rows and stream is not None:
                options = self.conditions()
                if options.get("max_products") is not None:
                    remaining = integer(options["max_products"])
            gas = options.get("collisions")
            if stream != (gas.random_stream if gas is not None else None):
                raise ValueError("Inconsistent random stream across independent particles")
            if remaining is not None:
                remaining -= sum(len(p.particle_id) for t in traces for p in t.collisions.products)
                if remaining < 0:
                    raise OverflowError("Product limit exceeded, cannot report truncated population")
            rows.append((start, traces))
        return _assemble(source, sorted(rows, key=lambda pair: pair[0]), options, self.cascade)


def _joined_source(groups):
    first = groups[0]
    columns = {name: np.concatenate([getattr(g, name) for g in groups])
               for name in ("particle_id", "weight", "time_s", "position_m", "velocity_m_s")}
    result = replace(first, **columns)
    for g in groups:
        result.matching_rows(g, particle_ids=g.particle_id)
    return result


def _join(source, parts, conditions):
    first = parts[0]
    events = [p.observation for p in parts]
    base = events[0]
    if any((o.method, o.planes, o.directions, o.origin.trial) !=
           (base.method, base.planes, base.directions, base.origin.trial) for o in events) or any(
            p.max_step_s != first.max_step_s or (p.tracks is None) != (first.tracks is None)
            or (p._steps is None) != (first._steps is None) for p in parts):
        raise ValueError("Inconsistent recording across independent particles")
    origin = MotionOrigin(source, base.origin.trial)
    columns = (np.concatenate([getattr(o, name) for o in events]) for name in
               ("particle_id", "time_s", "position_m", "velocity_m_s", "plane_index", "direction", "crossing"))
    observation = Observation(base.planes, base.directions, *columns,
                              tuple(chain.from_iterable(o.ends for o in events)),
                              method=base.method, source=source, origin=origin)
    tracks = None if first.tracks is None else tuple(replace(t, origin=origin) for p in parts for t in p.tracks)
    steps = None if first._steps is None else tuple(s for p in parts for s in p._steps)
    log, environment = first.collisions, ()
    if log is not None:
        logs = [part.collisions for part in parts]
        products = defaultdict(list)
        for record in logs:
            for group in record.products:
                products[group.cohort].append(group)
        log = replace(log, source=source, conditions=conditions["collisions"],
                      counts=MappingProxyType({k: v for r in logs for k, v in r.counts.items()}),
                      pending=MappingProxyType({k: v for r in logs for k, v in r.pending.items()}),
                      products=tuple(map(_joined_source, products.values())),
                      production=tuple(e for r in logs for e in r.production),
                      events=None if log.events is None else tuple(e for r in logs for e in r.events))
        environment = (conditions.get("field"), conditions.get("magnetic_field"),
                       tuple(conditions.get("boundaries", ())))
    return replace(first, observation=observation, tracks=tracks, _steps=steps, collisions=log,
                   _environment=environment, contacts=tuple(c for p in parts for c in p.contacts))


def _assemble(source, groups, conditions, cascade):
    """Reconstruct serial order, including breadth-first descendants."""
    by_cohort = defaultdict(list)
    offset = 0
    for start, traces in groups:
        primary = traces[0].source
        if start != offset or not len(primary.particle_id):
            raise ValueError("Missing or overlapping primary work")
        offset += len(primary.particle_id)
        source.batch(source.particle_id[start:offset]).require_same_births(primary)
        for trace in traces:
            by_cohort[trace.source.cohort].append(trace)
    if offset != len(source.particle_id):
        raise ValueError("Incomplete primary population")
    queue, results = deque([source]), []
    while queue:
        parent = queue.popleft()
        parts = by_cohort.pop(parent.cohort)
        if parent is not source:
            parent.require_same_births(_joined_source([p.source for p in parts]))
        result = _join(parent, parts, conditions)
        if not cascade:
            return result
        queue.extend(result.collisions.products)
        results.append(result)
    if by_cohort:
        raise ValueError("Unlinked secondary population")
    validate_production((r.source for r in results), (e for r in results for e in r.collisions.production))
    return tuple(results)
