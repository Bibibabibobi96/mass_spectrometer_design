"""Independent descendants in prescribed fields, without feedback on earlier motion."""

from collections import deque

from ...particles.provenance import validate_production
from ...physics.quantities import integer
from ..collisions import Collisions
from .field import trace_field


def trace_cascade(source, field=None, *, collisions: Collisions, stop_s, max_step_s, max_products,
                  magnetic_field=None, planes=(), boundaries=()):
    """Follow all real products to a common absolute time. Never return a truncated population."""
    left = integer(max_products)
    if type(collisions) is not Collisions or source.state_kind == "secondary" or not source.cohort:
        raise ValueError("Cascade requires named population and collisions")
    planes, boundaries = tuple(planes), tuple(boundaries)
    queue, results = deque([source]), []
    while queue:
        trace = trace_field(queue.popleft(), field, magnetic_field=magnetic_field, collisions=collisions,
                            max_products=left, max_step_s=max_step_s, stop_s=stop_s, planes=planes, boundaries=boundaries)
        for group in trace.collisions.products:
            left -= len(group.particle_id)
            queue.append(group)
        results.append(trace)
    validate_production((r.observation.source for r in results),
                        (event for r in results for event in r.collisions.production))
    return tuple(results)
