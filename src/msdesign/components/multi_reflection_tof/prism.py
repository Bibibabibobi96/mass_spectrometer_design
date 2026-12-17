"""Pure voltage selection and signed prism handoff measurements."""
from dataclasses import dataclass
from math import atan2, fsum
from typing import Literal

import numpy as np
from scipy.optimize import lsq_linear

from ...physics.quantities import array64, integer, real64, vector

Pair = tuple[float, float]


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
                value = real64(getattr(self, name))
                if value <= 0:
                    raise ValueError("invalid prism tolerance")
                object.__setattr__(self, name, value)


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
        object.__setattr__(self, "max_flights", integer(self.max_flights))
        object.__setattr__(self, "active_axes", tuple(map(integer, self.active_axes)))
        object.__setattr__(self, "residual_scales", vector(self.residual_scales, 2))
        object.__setattr__(self, "relative_steps", vector(self.relative_steps, 3))
        object.__setattr__(self, "rank_tolerance", real64(self.rank_tolerance))
        if (self.max_flights < 1
                or len(set(self.active_axes)) != len(self.active_axes)
                or not set(self.active_axes) <= {0, 1} or min(self.residual_scales) <= 0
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


def forward_angle_rad(vy_m_s: float, vz_m_s: float) -> float:
    """Signed orientation at an outward, positive-z reference crossing."""
    vy_m_s, vz_m_s = real64(vy_m_s), real64(vz_m_s)
    if vz_m_s <= 0:
        raise ValueError("prism reference requires positive finite axial velocity")
    return atan2(vy_m_s, vz_m_s)


def prism_response_settings(basis, voltages_v, *, reference_charge_state, settings_v=None):
    """Map physical P1/P2 electrode voltages to a steady 10 kV-normalized response."""
    axes = ("15", "16")  # zero-based analyzer vector entries for electrodes 16 and 17
    pair = array64(voltages_v)
    reference_charge_state = integer(reference_charge_state)
    if (reference_charge_state not in (-1, 1) or pair.shape != (2,)
            or pair[0] * reference_charge_state <= 0 or pair[1] * reference_charge_state >= 0):
        raise ValueError("prism electrode polarity disagrees with the reference ion")
    if basis.get("phase") != "steady" or tuple(basis.get("axes", ())) != axes:
        raise ValueError("response basis disagrees with path-ordered prism electrodes")
    baseline, *endpoints = ({key: real64(value) for key, value in row.items()}
                            for row in basis["voltages"])
    keys = set(map(str, range(len(baseline))))
    if (not set(axes) <= keys or len(endpoints) != 2
            or any(set(row) != keys for row in (baseline, *endpoints))):
        raise ValueError("invalid electrode voltage vectors")
    steps = []
    for axis, endpoint in zip(axes, endpoints, strict=True):
        if {key for key in keys if baseline[key] != endpoint[key]} != {axis}:
            raise ValueError("response endpoint changes the wrong electrode")
        steps.append(endpoint[axis] - baseline[axis])
    weights = (pair - [baseline[axis] for axis in axes]) / np.asarray(steps, dtype=np.float64)
    mapped = 10000.0 * np.array([fsum([1., *(-weights)]), *weights])
    if not np.isfinite(mapped).all():
        raise ValueError("prism response settings overflow")
    if settings_v is not None:
        supplied = array64(settings_v)
        if supplied.shape != (3,) or not np.allclose(mapped, supplied, rtol=0, atol=1e-8):
            raise ValueError("native response settings disagree with electrode voltages")
    return tuple(map(float, mapped))


def choose_prism_trial(target: PrismTarget, policy: PrismPolicy, trials,
                       *, field_id: str) -> PrismDecision:
    """Reconstruct the bounded local response from the available flight prefix.

    Earlier generations count and prevent duplicate trials. Their observations
    never initialize the response fit. A spent point is avoided by returning
    toward the last eligible anchor along the same voltage chord.
    """
    trials = tuple(trials)
    flights = sum(trial.status != "not_started" for trial in trials)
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
    cursor = 1
    while True:
        error = (observed - mean) / scales
        magnitude = np.max(np.abs(error))
        tier = 0 if magnitude > 10 else 1 if magnitude > 2 else 2
        scale = np.maximum(np.abs(center), 1.0)
        radius = policy.relative_steps[tier] * scale
        lo = np.maximum(bounds[:, 0], center - radius)
        hi = np.minimum(bounds[:, 1], center + radius)
        if jacobian is None:
            axis = active[len(columns)]
            probe = center.copy()
            probe[axis] = hi[axis] if center[axis] >= 0 else lo[axis]
            if probe[axis] == center[axis]:
                probe[axis] = lo[axis] if center[axis] >= 0 else hi[axis]
            expected = unused(probe, center)
        else:
            singular = np.linalg.svd(jacobian * scale[active], compute_uv=False)
            if singular[-1] <= singular[0] * policy.rank_tolerance:
                return decision("stop", center, "rank_deficient")
            solution = lsq_linear(jacobian, -error, bounds=((lo - center)[active], (hi - center)[active]))
            if not solution.success:
                return decision("stop", center, "no_bounded_solution")
            candidate = center.copy()
            candidate[active] = np.clip(center[active] + solution.x, lo[active], hi[active])
            expected = unused(candidate, center)
        if expected is None or tuple(expected) in {trial.voltages_v for trial in prefix[:cursor]}:
            return decision("stop", center, "no_distinct_voltage")
        if cursor == len(prefix):
            return result_for(expected)
        trial = prefix[cursor]
        if not recorded(expected, trial):
            return decision("stop", expected, "prefix_voltage_diverged")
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

@dataclass(frozen=True)
class PrismHandoff:
    stage: str
    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    turn_time_s: float | None = None
    turn_y_m: float | None = None
    angle_rad: float | None = None


def accepts_handoff(decision: PrismDecision, angle_rad: float) -> bool:
    """A P2 reference must point toward positive drift, even for measurement only."""
    return decision.action in ("measured", "qualified") and np.isfinite(angle_rad) and angle_rad > 0


def measure_prism_handoff(time_s, position_m, velocity_m_s, *, first_prism_exit_z_m,
                          negative_mirror_entrance_z_m, second_prism_entry_z_m,
                          stage="first_prism", second_entry_y_m=None, p2_reference_z_m=None, p2_aperture_xy_m=None,
                          positive_mirror_bounds_z_m=None, coverage_complete=True):
    """Use ordered signed crossings of a centre-track at surveyed MR planes."""
    t = np.asarray(time_s, dtype=float)
    p = np.asarray(position_m, dtype=float)
    v = np.asarray(velocity_m_s, dtype=float)
    if (not coverage_complete or t.ndim != 1 or len(t) < 2 or p.shape != (len(t), 3)
            or v.shape != p.shape or not np.all(np.diff(t) > 0) or not np.isfinite(t).all()
            or not np.isfinite(p).all() or not np.isfinite(v).all()):
        raise ValueError("prism handoff requires a complete ordered track")

    def crossing(plane, direction, after, aperture=None):
        d = direction * (p[:, 2] - plane)
        candidates = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
        for index in candidates:
            # Touching the plane and reversing on the next recorded step is not a passage.
            if d[index + 1] == 0 and (index + 2 == len(d) or d[index + 2] <= 0):
                continue
            fraction = -d[index] / (d[index + 1] - d[index])
            time = t[index] + fraction * (t[index + 1] - t[index])
            point = p[index] + fraction * (p[index + 1] - p[index])
            velocity = v[index] + fraction * (v[index + 1] - v[index])
            if time <= after or direction * velocity[2] <= 0:
                continue
            if aperture is None or all(lo <= x <= hi for x, (lo, hi) in zip(point[:2], aperture, strict=True)):
                return float(time), tuple(map(float, point)), tuple(map(float, velocity))
        raise ValueError("required signed prism crossing is absent")

    exit_first = crossing(first_prism_exit_z_m, -1, -np.inf)
    enter_mirror = crossing(negative_mirror_entrance_z_m, -1, exit_first[0])
    leave_mirror = crossing(negative_mirror_entrance_z_m, 1, enter_mirror[0])
    entry_aperture = None if second_entry_y_m is None else ((-np.inf, np.inf), second_entry_y_m)
    enter_second = crossing(second_prism_entry_z_m, 1, leave_mirror[0], aperture=entry_aperture)
    if stage == "first_prism":
        return PrismHandoff(stage, *enter_second)
    if stage != "second_prism" or p2_reference_z_m is None or positive_mirror_bounds_z_m is None:
        raise ValueError("second prism requires reference and positive mirror geometry")
    reference = crossing(p2_reference_z_m, 1, enter_second[0], aperture=p2_aperture_xy_m)
    turns = np.flatnonzero((v[:-1, 2] > 0) & (v[1:, 2] <= 0) & (t[1:] > reference[0]))
    lo, hi = positive_mirror_bounds_z_m
    for index in turns:
        fraction = v[index, 2] / (v[index, 2] - v[index + 1, 2])
        time = t[index] + fraction * (t[index + 1] - t[index])
        point = p[index] + fraction * (p[index + 1] - p[index])
        if time > reference[0] and lo <= point[2] <= hi:
            return PrismHandoff(stage, *reference, float(time), float(point[1]),
                                forward_angle_rad(reference[2][1], reference[2][2]))
    raise ValueError("positive mirror turn is absent after the P2 reference crossing")
