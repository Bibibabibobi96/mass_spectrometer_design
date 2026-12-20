"""Outer spatial refinement, inner decisions from complete continuous flights."""

from typing import NamedTuple

from ..fields.accuracy import FieldAccuracy
from ..physics.quantities import boolean, integer
from .replay import ReplayPass, replay


class RefinementResult(NamedTuple):
    accuracy: FieldAccuracy
    flight: ReplayPass
    rounds: int
    reason: str


def refine_flights(source, initial, *, prepare, propose, compare, max_rounds, decisions=(),
                   check=None, resolve_drives=None):
    """prepare(accuracy) gives a basis and a single-flight callable. No implicit retries.

    propose(flight) returns (next accuracy or None, current path covered).
    compare(old, fixed, new) assesses field error and retiming separately.
    """
    budget, decisions = integer(max_rounds), tuple(decisions)
    if type(initial) is not FieldAccuracy or budget <= 0:
        raise ValueError("Specify global accuracy and positive round limit")
    if decisions:
        if check is None:
            raise ValueError("Control replay requires common sampling conditions")
        check.source.require_same_births(source)
    previous, spec, seen = None, initial, []
    for index in range(1, budget+1):
        basis, trace = prepare(spec)
        if previous is not None:
            old = previous.basis
            if ((basis.clock_phase, basis.random_stream, basis.dynamics)
                    != (old.clock_phase, old.random_stream, old.dynamics)):
                raise ValueError("Refinement changed clock, fixed dynamics or random basis")
            if basis == old:
                raise ValueError("Refinement retained same motion and coverage basis")
        seen.append(spec)

        def run(controls):
            table = None if resolve_drives is None else resolve_drives(controls)
            return trace(source, controls=controls).require(source, basis, controls, drives=table)

        current = run(())
        if current.ends is None:
            raise ValueError("Full tracking lacks termination")
        fixed = None
        for decide in decisions:
            control = decide(current)
            if control is None:
                return RefinementResult(spec, current, index, "no_trigger")
            current = replay(trace, current, control, basis=basis, check=check, resolve_drives=resolve_drives)
        if previous is not None and (current.controls == previous.controls or
                                     current.drives is not None and current.drives == previous.drives):
            # Re-observed times can differ even when hardware quantization gives the
            # very same waveform. Keep the actual evidence of the pass we reused.
            fixed = current
        next_spec, covered = propose(current)
        covered = boolean(covered)
        reason = "unverified"
        if previous is not None:
            if fixed is None:
                fixed = run(previous.controls)
            if fixed.ends is None:
                raise ValueError("Fixed-control comparison lacks termination")
            if fixed.drives != previous.drives:
                raise ValueError("Fixed-control comparison changed effective drives")
            verdict = compare(previous, fixed, current)
            if verdict not in ("stable", "changed", "noise", "missing"):
                raise ValueError("Specify field, control and motion comparison outcome")
            if verdict in ("noise", "missing"):
                return RefinementResult(spec, current, index, verdict)
            if covered and verdict == "stable":
                return RefinementResult(spec, current, index, "converged")
            reason = "unstable" if covered else "uncovered"
        if next_spec is None:
            return RefinementResult(spec, current, index, reason if covered else "uncovered")
        if type(next_spec) is not FieldAccuracy:
            raise ValueError("Specify complete next accuracy requirements")
        if (next_spec.overall.quantity != initial.overall.quantity
                or next_spec.overall.axes != initial.overall.axes
                or any(x > y for x, y in zip(next_spec.overall.spacing_m, initial.overall.spacing_m))
                or not set(initial.refinements).issubset(next_spec.refinements)):
            raise ValueError("Trajectory refinement cannot replace initial geometry or relax global accuracy")
        if next_spec in seen:
            return RefinementResult(spec, current, index, "cycle")
        previous, spec = current, next_spec
    return RefinementResult(seen[-1], current, budget, "budget")
