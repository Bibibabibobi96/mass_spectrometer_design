"""Linear response and measurement statistics on bound incidence records."""

from collections.abc import Mapping
from math import fsum
from typing import NamedTuple

import numpy as np

from ...measurement.response import JointResponse, ResponseScope, check_chain
from ...measurement.signals import Events
from ...particles.streams import particle_rng
from ...physics.quantities import array64, channel_key, immutable, integers64, real64, vector
from ...tracing.terminal import StopReason
from .incidents import Incidents, Interactions


class DetectorResponse(NamedTuple):
    events: Incidents | Interactions
    response: ResponseScope
    hit_s: np.ndarray
    candidate_s: np.ndarray
    ungated_weight: np.ndarray
    in_gate: np.ndarray
    expected_weight: np.ndarray
    live_fraction: float
    prior: tuple[ResponseScope, ...]

    def expected_charge(self, channel, charge_c):
        """Ordered mean contributions before the analysis gate, independent of the source history."""
        if self.events.source.weight_kind != "count" or channel_key(channel)[0] != self.response.effects[-1][0]:
            raise ValueError("Require incident counts and a channel on the responding instance")
        order = np.argsort(self.candidate_s, kind="stable")
        return Events(channel, self.candidate_s[order], self.ungated_weight[order]*real64(charge_c),
                      "expectation", (*self.prior, self.response))


def _column(events, value):
    if callable(value):
        return array64([real64(value(events, i)) for i in range(len(events.rows))])
    if isinstance(value, Mapping):
        accepted = events.particle_id
        if len(value) != len(accepted) or set(integers64(value)) != set(accepted):
            raise ValueError("Specify exactly one response per unambiguous particle ID")
        return array64([value[i] for i in accepted])
    return real64(value)


def _check_response(events, response, prior):
    check_chain(*prior, response)
    first = prior[0] if prior else response
    if first.effects[0][0] != (events.target or events.plane.key)[0]:
        raise ValueError("Response starts on a different physical instance")


def linear_response(events: Incidents | Interactions, *, response: ResponseScope, efficiency, delay_s,
                    jitter_s, window_s, gates_s, prior=()):
    """Expected response, in original event order. Gating applies to the delayed timestamp.

    Supply constants, mappings by unique ID or functions (events, row). Jitter is a realized offset,
    not a width. None for gates means live throughout the acquisition window.
    """
    prior = tuple(prior)
    _check_response(events, response, prior)
    hit = events.time_s
    probability, delay, offsets = (_column(events, v) for v in (efficiency, delay_s, jitter_s))
    if np.any((probability < 0) | (probability > 1)) or np.any(delay < 0) or np.any(delay+offsets < 0):
        raise ValueError("Specify probabilities and causal detector delays")
    registered = array64(hit + (delay+offsets))
    start, stop = vector(window_s, 2)
    if stop <= start:
        raise ValueError("Specify a positive acquisition duration")
    gates = [(start, stop)] if gates_s is None else gates_s
    live = np.zeros(len(hit), dtype=bool)
    duration, previous = 0., start
    for gate in gates:
        a, b = vector(gate, 2)
        if not previous <= a < b <= stop:
            raise ValueError("Require disjoint ordered gates within acquisition")
        live |= (a <= registered) & (registered < b)
        duration += b-a
        previous = b
    expected = events.source.weight[events.parent_rows]*probability
    return DetectorResponse(events, response, hit, immutable(registered), immutable(expected),
                            immutable(live.view(np.uint8)).view(bool), immutable(expected*live),
                            duration/(stop-start), prior)


class ChargeBalance(NamedTuple):
    known_c: float | None
    known_a: float | None
    complete: bool


def collection(*records: Incidents, duration_s=None, effective_c=None, closed=False):
    """Signed contribution. Use either absorptions, an empirical charge or an oriented surface.

    For a control surface, +normal points out. Supply both directions for each cohort.
    Closure also requires the caller's physical evidence for all escaping products.
    """
    if not records or type(closed) is not bool:
        raise ValueError("Supply collection records and declare physical closure")
    first = records[0]
    kind = first.source.weight_kind
    if duration_s is not None:
        duration_s = real64(duration_s)
    if kind not in ("count", "rate") or duration_s is not None and (kind != "count" or duration_s <= 0):
        raise ValueError("Need physical counts or rates. Divide counts by exposure only once")
    if effective_c is not None and len(records) != 1:
        raise ValueError("Effective charge already accounts for the declared response")
    known, seen = [], {}
    for item in records:
        if ((item.source.weight_kind, item.source.weight_basis) != (kind, first.source.weight_basis)
                or (item.target, item.plane, item.gate_s, item.end_on, item.offset_m, item.depth_atol_m)
                != (first.target, first.plane, first.gate_s, first.end_on, first.offset_m, first.depth_atol_m)):
            raise ValueError("Specify one boundary, window and common calibration")
        key = (item.source.cohort, item.direction)
        if key in seen:
            raise ValueError("Do not duplicate a population contribution")
        seen[key] = item.observation
        if effective_c is not None:
            q = _column(item, effective_c)
        elif item.target is None:
            if item.crossing is not None:
                raise ValueError("Net flux requires all visits")
            q = -item.direction*item.source.species.charge_c
        elif item.absorbed:
            q = item.source.species.charge_c
        else:
            raise ValueError("Contact alone does not establish absorbed charge")
        if item.crossing is not None or item.outcomes.missing_ids.size or item.outcomes.pending_ids.size:
            closed = False
        known.append(fsum(np.atleast_1d(item.source.weight[item.parent_rows]*q)))
    if first.target is None and effective_c is None:
        for item in records:
            if seen.get((item.source.cohort, -item.direction)) is not item.observation:
                raise ValueError("Resolve both directions on the same original record")
            if closed and item.direction < 0:
                for end in item.observation.ends:
                    if (not end.complete or end.reason in (StopReason.UNKNOWN, StopReason.SOLVER_FAILURE)
                            or end.reason in (StopReason.DURATION, StopReason.PLANE)
                            and (item.gate_s is None or end.stop_s is None or end.stop_s < item.gate_s[1])):
                        closed = False
                        break
    value = real64(fsum(known))
    if kind == "rate":
        return ChargeBalance(None, value, closed)
    return ChargeBalance(value, None if duration_s is None else real64(value/duration_s), closed)


def mixture_response(fractions, probabilities, conditional):
    """Per-incident success probability, unconditional and success-conditioned means."""
    w, p, q = map(array64, (fractions, probabilities, conditional))
    if (w.ndim != 1 or w.shape != p.shape or w.shape != q.shape or np.any(w < 0)
            or abs(fsum(w)-1) > 1e-12 or np.any((p < 0) | (p > 1))):
        raise ValueError("Specify aligned incident fractions and probabilities")
    success, mean = fsum(w*p), fsum(w*p*q)
    return success, mean, mean/success if success else None


def _streams(events, seed, sample_group, process):
    # Time is a physical visit key, independent of filtering, sorting and chunk size.
    key = events.target or events.plane.key
    for pid, t in zip(events.particle_id, events.time_s, strict=True):
        yield particle_rng(seed, pid, repr((events.source.cohort, key, t.item().hex(), process)),
                           sample_group=sample_group)


class PacketCounts(NamedTuple):
    events: Incidents | Interactions
    response: ResponseScope
    counts: np.ndarray
    population: str
    seed: int
    sample_group: str


def independent_counts(events, *, response: ResponseScope, efficiency, population, seed, sample_group, prior=()):
    """One draw per independent packet. Counts carry no synthetic individual timestamps."""
    _check_response(events, response, tuple(prior))
    if events.source.weight_kind != "count" or len(set(events.particle_id)) != len(events.rows):
        raise ValueError("Need independent incident counts, not rates or correlated visits")
    n = events.source.weight[events.parent_rows]
    p = np.broadcast_to(_column(events, efficiency), n.shape)
    if np.any((p < 0) | (p > 1)) or population not in ("fixed", "poisson"):
        raise ValueError("Declare an incident number law and valid efficiency")
    fixed = population == "fixed"
    if fixed and np.any(n != np.floor(n)):
        raise ValueError("Fixed particle counts must be integral")
    streams = _streams(events, seed, sample_group, (population, response.effects))
    counts = integers64(r.binomial(int(k), prob) if fixed else r.poisson(k*prob)
                        for r, k, prob in zip(streams, n, p, strict=True))
    return PacketCounts(events, response, counts, population, seed, sample_group)


class DetectorSample(NamedTuple):
    events: Incidents | Interactions
    samples: JointResponse
    sample_rows: np.ndarray
    scope: str
    seed: int
    sample_group: str
    prior: tuple[ResponseScope, ...]

    def channel(self, name):
        """Return time-ordered charges and the original (incident, joint output) rows."""
        instance = self.samples.scope.effects[-1][0]
        rows = sorted((t, i, j, out.charge_c) for i, j, t, out in self.outputs() if out.channel == name)
        if not any(out.channel == name for row in self.samples.rows for out in row):
            raise ValueError("Channel absent from joint response")
        stream = Events((instance, name), [t for t, *_ in rows], [q for *_, q in rows],
                        self.scope, (*self.prior, self.samples.scope))
        return stream, tuple((i, j) for _, i, j, _ in rows)

    def outputs(self):
        """Retain incident and output slots. Empty rows remain represented in sample_rows."""
        for i, row in enumerate(self.sample_rows):
            for j, output in enumerate(self.samples.rows[row]):
                yield i, j, self.events.time_s[i]+output.delay_s, output


def sample_outputs(events, samples: JointResponse, *, operating_point, scope, seed, sample_group, prior=()):
    """Bootstrap whole joint rows for individual arrivals under independent response draws."""
    prior = tuple(prior)
    _check_response(events, samples.scope, prior)
    if samples.denominator != "incident" or operating_point != samples.scope.operating_point:
        raise ValueError("Require an unconditional sample at the specified working point")
    if (events.source.weight_kind != "count" or np.any(events.source.weight[events.parent_rows] != 1)
            or scope not in ("hardware", "selected")):
        raise ValueError("Specify individual events and hardware or selected scope")
    if scope == "hardware":
        if isinstance(events, Incidents):
            if (events.crossing is not None or events.gate_s is not None or events.absorbed
                    or events.outcomes.missing_ids.size or events.outcomes.pending_ids.size):
                raise ValueError("Retain all hardware incidents before study filters")
        elif events.action is not None:
            raise ValueError("Retain all hardware interactions")
    rng = _streams(events, seed, sample_group, samples.scope.effects)
    rows = integers64(r.integers(len(samples.rows)) for r in rng)
    return DetectorSample(events, samples, rows, scope, seed, sample_group, prior)
