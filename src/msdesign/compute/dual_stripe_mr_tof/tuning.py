"""Voltage proposals for dual-prism injection and return tuning."""
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...analysis.search import LinearFit, bounded_correction, constrained_fit
from ...analysis.sensitivity import Slopes
from ...physics.quantities import array64, integer, real64, vector

Pair = tuple[float, float]


def tolerance(value):
    value = real64(value)
    if value <= 0:
        raise ValueError("invalid prism tolerance")
    return value


def search_limits(max_flights, active_axes):
    limit, axes = integer(max_flights), tuple(map(integer, active_axes))
    if limit < 1 or len(set(axes)) != len(axes) or not set(axes) <= {0, 1}:
        raise ValueError("invalid prism search controls")
    return limit, axes


@dataclass(frozen=True)
class PrismTarget:
    position_m: float
    angle_rad: float
    position_tolerance_m: float | None = None
    angle_tolerance_rad: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "position_m", real64(self.position_m))
        object.__setattr__(self, "angle_rad", real64(self.angle_rad))
        for name in ("position_tolerance_m", "angle_tolerance_rad"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, tolerance(getattr(self, name)))


@dataclass(frozen=True)
class PrismPolicy:
    seed_v: Pair
    bounds_v: tuple[Pair, Pair]
    max_flights: int = 1
    active_axes: tuple[int, ...] = (0, 1)
    residual_scales: Pair = (1e-5, np.deg2rad(0.01))
    relative_steps: tuple[float, float, float] = (0.01, 0.0025, 0.0005)
    rank_tolerance: float = 1e-8

    def __post_init__(self):
        seed = vector(self.seed_v, 2)
        bounds = tuple(vector(pair, 2) for pair in self.bounds_v)
        if len(bounds) != 2 or any(lo >= hi or not lo <= v <= hi for v, (lo, hi) in zip(seed, bounds)):
            raise ValueError("invalid prism voltage bounds or seed")
        object.__setattr__(self, "seed_v", seed)
        object.__setattr__(self, "bounds_v", bounds)
        limit, axes = search_limits(self.max_flights, self.active_axes)
        object.__setattr__(self, "max_flights", limit)
        object.__setattr__(self, "active_axes", axes)
        object.__setattr__(self, "residual_scales", vector(self.residual_scales, 2))
        object.__setattr__(self, "relative_steps", vector(self.relative_steps, 3))
        object.__setattr__(self, "rank_tolerance", real64(self.rank_tolerance))
        if (min(self.residual_scales) <= 0
                or min(self.relative_steps) <= 0 or not 0 < self.rank_tolerance < 1):
            raise ValueError("invalid prism search controls")


@dataclass(frozen=True)
class PrismTrial:
    voltages_v: Pair
    field_id: str
    status: Literal["valid", "truncated", "invalid", "flown", "not_started", "unknown"]
    position_m: float | None = None
    angle_rad: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "voltages_v", vector(self.voltages_v, 2))
        for name in ("position_m", "angle_rad"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, real64(getattr(self, name)))
        if (not self.field_id or self.status not in
                {"valid", "truncated", "invalid", "flown", "not_started", "unknown"}):
            raise ValueError("invalid prism trial identity")
        if self.status == "valid" and None in (self.position_m, self.angle_rad):
            raise ValueError("valid prism trial needs complete finite residual inputs")


@dataclass(frozen=True)
class PrismDecision:
    action: Literal["fly", "analyze", "qualified", "measured", "stop"]
    voltages_v: Pair | None
    reason: str
    flights: int
    fit_points: int


def _voltage_step(policy, bounds, center, error, active, jacobian, column):
    """Probe one unresolved axis or solve the measured local response in the same bounds."""
    magnitude = np.max(np.abs(error))
    tier = 0 if magnitude > 10 else 1 if magnitude > 2 else 2
    scale = np.maximum(np.abs(center), 1.0)
    radius = policy.relative_steps[tier] * scale
    lo = np.maximum(bounds[:, 0], center - radius)
    hi = np.minimum(bounds[:, 1], center + radius)
    candidate = center.copy()
    if jacobian is None:
        axis = active[column]
        outward, inward = (hi, lo) if center[axis] >= 0 else (lo, hi)
        candidate[axis] = outward[axis] if outward[axis] != center[axis] else inward[axis]
    else:
        step = bounded_correction(jacobian, error, lower=(lo-center)[active], upper=(hi-center)[active],
                                  scales=scale[active], rank_tolerance=policy.rank_tolerance)
        if step.point is None:
            return None, step.reason
        candidate[active] += step.point
    return candidate, None


def choose_prism_trial(target: PrismTarget, policy: PrismPolicy, trials,
                       *, field_id: str, reused=0) -> PrismDecision:
    """Reconstruct the bounded local response from the available flight prefix.

    Prior measurements prevent duplicate trials. Reused observations cost no new flight. Their observations
    never initialize the response fit. A spent point is avoided by returning
    toward the last eligible anchor along the same voltage chord.
    """
    trials = tuple(trials)
    recorded_count = sum(t.status != "not_started" for t in trials)
    if not 0 <= integer(reused) <= recorded_count:
        raise ValueError("Reuse count exceeds available candidates")
    flights = recorded_count - reused
    fit_points = sum(trial.status == "valid" and trial.field_id == field_id for trial in trials)
    def decision(action, pair, reason):
        return PrismDecision(action, None if pair is None else tuple(map(float, pair)),
                             reason, flights, fit_points)

    if any(trial.status == "unknown" for trial in trials):
        return decision("stop", None, "execution_unknown")
    pending = next((trial for trial in trials if trial.status == "flown"), None)
    if pending is not None:
        if pending.field_id != field_id:
            return decision("stop", None, "previous_field_analysis_pending")
        return decision("analyze", pending.voltages_v, "recorded_fly")
    if flights > policy.max_flights:
        return decision("stop", None, "budget_exceeded")

    seed = np.asarray(policy.seed_v, dtype=np.float64)
    bounds = np.asarray(policy.bounds_v, dtype=np.float64)
    fixed = [axis for axis in range(2) if axis not in policy.active_axes]

    def legal(pair):
        return (np.isfinite(pair).all() and np.all(bounds[:, 0] <= pair)
                and np.all(pair <= bounds[:, 1]) and np.array_equal(pair[fixed], seed[fixed]))

    prefix = []
    spent = set()
    anchor = None
    measurements = {}
    for trial in trials:
        if trial.status == "not_started":
            continue
        pair = tuple(trial.voltages_v)
        if pair in spent or pair in measurements:
            raise ValueError("duplicate prism trial voltage")
        if trial.field_id != field_id or trial.status in ("truncated", "invalid"):
            spent.add(pair)
            if not prefix and trial.status == "valid":
                previous = np.asarray(pair, dtype=np.float64)
                if legal(previous):
                    anchor = previous
            continue
        prefix.append(trial)
        measurements[pair] = np.asarray((trial.position_m, trial.angle_rad))

    def unused(pair, reference):
        while tuple(pair) in spent:
            if reference is None:
                return None
            midpoint = pair / 2 + reference / 2
            if np.array_equal(midpoint, pair) or np.array_equal(midpoint, reference):
                return None
            pair = midpoint
        return pair

    def result_for(pair):
        if pair is None or tuple(pair) in spent or tuple(pair) in measurements:
            return decision("stop", None, "no_distinct_voltage")
        if not legal(pair):
            return decision("stop", None, "voltage_constraints")
        if flights >= policy.max_flights:
            return decision("stop", pair, "budget_exhausted")
        return decision("fly", pair, "next_voltage")

    baseline = unused(seed, anchor)
    if baseline is None or not prefix:
        return result_for(baseline)
    mean = np.asarray((target.position_m, target.angle_rad))
    scales = np.asarray(policy.residual_scales)
    tolerances = (target.position_tolerance_m, target.angle_tolerance_rad)
    criteria = np.array([axis for axis, value in enumerate(tolerances) if value is not None], dtype=int)
    limits = np.array([tolerances[axis] for axis in criteria])
    def passes(observed):
        return len(criteria) > 0 and np.all(np.abs((observed - mean)[criteria]) <= limits)

    # Follow the same prefix at replay time even if native voltages were stored
    # after rounding to float64. The equality marker identifies historical drift.
    def recorded(expected, trial):
        pair = np.asarray(trial.voltages_v, dtype=np.float64)
        return legal(pair) and np.allclose(expected, pair, rtol=0, atol=1e-7)

    if not recorded(baseline, prefix[0]):
        return decision("stop", baseline, "prefix_voltage_diverged")
    center = np.asarray(prefix[0].voltages_v, dtype=np.float64)
    observed = measurements[tuple(center)]
    if not len(criteria):
        return decision("measured", center, "measurement_only")
    if passes(observed):
        return decision("qualified", center, "within_tolerances")
    if not policy.active_axes:
        return decision("stop", center, "voltage_fixed")

    active = list(policy.active_axes)
    columns = []
    jacobian = None
    seen = {prefix[0].voltages_v}
    cursor = 1
    while True:
        error = (observed - mean) / scales
        candidate, reason = _voltage_step(policy, bounds, center, error, active, jacobian, len(columns))
        if candidate is None:
            return decision("stop", center, reason)
        expected = unused(candidate, center)
        if expected is None or tuple(expected) in seen:
            return decision("stop", center, "no_distinct_voltage")
        if cursor == len(prefix):
            return result_for(expected)
        trial = prefix[cursor]
        if not recorded(expected, trial):
            return decision("stop", expected, "prefix_voltage_diverged")
        seen.add(trial.voltages_v)
        cursor += 1
        candidate = np.asarray(trial.voltages_v, dtype=np.float64)
        measured = measurements[tuple(candidate)]
        if passes(measured):
            return decision("qualified", candidate, "within_tolerances")
        delta = (candidate - center)[active]
        response = (measured - observed) / scales
        if jacobian is None:
            if delta[len(columns)] == 0:
                return decision("stop", center, "no_distinct_voltage")
            columns.append(response / delta[len(columns)])
            if len(columns) == len(active):
                jacobian = np.column_stack(columns)
        else:
            if np.linalg.norm((measured - mean) / scales) >= np.linalg.norm(error):
                return decision("stop", center, "residual_not_improved")
            jacobian += np.outer(response - jacobian @ delta, delta) / (delta @ delta)
            center, observed = candidate, measured


def accepts_handoff(decision: PrismDecision, angle_rad: float) -> bool:
    """A P2 reference must point toward positive drift, even for measurement only."""
    return decision.action in ("measured", "qualified") and np.isfinite(angle_rad) and angle_rad > 0


@dataclass(frozen=True)
class Correction:
    controls: tuple[str, ...]
    outputs: tuple[str, ...]
    fit: LinearFit
    coarse_residual: tuple[float, ...]
    fine_residual: tuple[float, ...]
    active_bounds: tuple[str, ...]
    proposal: tuple[float, ...] | None
    status: str


def coupled_step(*, point, bounds, scales, residuals, tolerances, response: Slopes, rank_tolerance):
    """One bounded proposal. Matrix axes follow residual and control insertion order.
    Works for mechanical, electrical and timing controls with explicit SI scales.
    """
    axes, rows = tuple(point), tuple(residuals)
    if (not axes or not rows or set(axes) != set(bounds) or set(axes) != set(scales)
            or set(rows) != set(tolerances) or not all(isinstance(s, str) and s for s in axes+rows)):
        raise ValueError("Require matching named controls and residuals")
    x = array64([point[k] for k in axes])
    limits = array64([bounds[k] for k in axes])
    scale = array64([scales[k] for k in axes])
    r = array64([residuals[k] for k in rows])
    tol = array64([tolerances[k] for k in rows])
    coarse, fine = map(array64, response)
    if (limits.shape != (len(x), 2) or np.any(x < limits[:, 0]) or np.any(x > limits[:, 1])
            or np.any(tol <= 0) or fine.shape != (len(r), len(x)) or coarse.shape != fine.shape):
        raise ValueError("Inconsistent bounds, tolerances or response dimensions")
    fit = constrained_fit(fine/tol[:, None], r/tol, lower=limits[:, 0]-x, upper=limits[:, 1]-x,
                          scales=scale, rank_tolerance=rank_tolerance)
    trial = np.clip(x+fit.step, *limits.T)
    active = tuple(k for k, v, pair in zip(axes, trial, limits, strict=True) if v in pair)
    a, b = (r+jac @ (trial-x) for jac in (coarse, fine))
    if np.all(abs(r) <= tol):
        status = "within_tolerances"
    elif fit.rank < fit.free:
        status = "rank_deficient"
    elif np.linalg.norm(b/tol) >= fit.initial_norm:
        status = "no_improvement"
    elif np.linalg.norm(a/tol) >= fit.initial_norm or np.any(abs(a-b) > tol):
        status = "check_response"
    elif any(np.max(abs(pred/tol)) > np.max(abs(r/tol)) or
             np.any((abs(r) <= tol) & (abs(pred) > tol)) for pred in (a, b)):
        status = "tradeoff"
    else:
        status = "proposal"
    return Correction(axes, rows, fit, vector(a, len(r)), vector(b, len(r)), active,
                      vector(trial, len(x)) if status == "proposal" else None, status)
