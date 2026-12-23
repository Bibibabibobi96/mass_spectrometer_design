"""First-order optics from measured states. No assumption of periodicity or a six-axis lattice."""

from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, real64
from .sensitivity import Slopes, central_slopes


class Axis(NamedTuple):
    quantity: str
    unit: str
    target: tuple[str, ...] = ()


def physical_axes(group):
    axes = tuple(group)
    if not axes or any(not isinstance(a, Axis) or not isinstance(a.target, tuple)
                       or not all(isinstance(s, str) and s.strip() for s in (a.quantity, a.unit, *a.target))
                       for a in axes):
        raise ValueError("Specify physical quantities, units and optional target paths")
    if len({(a.quantity, a.target) for a in axes}) != len(axes):
        raise ValueError("Repeating a physical axis in different units adds no independent direction")
    return axes


def probe_offsets(steps):
    """Reference followed by -h, +h, -h/2, +h/2 blocks in independent axis order."""
    h = array64(steps)
    if h.ndim != 1 or not h.size or np.any(h/2 <= 0):
        raise ValueError("Provide positive, resolvable steps")
    d = np.diag(h)
    return np.vstack((np.zeros_like(h), -d, d, -d/2, d/2))


class ProbeResponse(NamedTuple):
    inputs: tuple[Axis, ...]
    outputs: tuple[Axis, ...]
    reference_input: np.ndarray
    reference_output: np.ndarray
    steps: np.ndarray
    slopes: Slopes
    branch: object
    evidence: tuple

    def predict(self, offsets):
        """Both estimates in physical units. Compare with independent observations."""
        x = array64(offsets)
        if x.shape[-1:] != self.steps.shape:
            raise ValueError("Use the original input axes")
        return Slopes(*(self.reference_output + x @ m.T for m in self.slopes))

    def slope_errors(self, output_errors):
        """Worst-case contribution of absolute measurement bounds in probe row order."""
        errors = array64(output_errors)
        if errors.shape != (len(self.evidence), len(self.outputs)) or np.any(errors < 0):
            raise ValueError("Provide nonnegative output errors for each probe and observable")
        lo, hi, left, right = np.split(errors[1:].T, 4, axis=1)
        return Slopes(immutable((lo+hi)/(2*self.steps)), immutable((left+right)/self.steps))


def probe_response(inputs, outputs, *, settings, measured, branches, evidence):
    """One matched path per row, in probe_offsets order. Use actual independent settings.

    Select each station separately so a loss cannot invalidate an earlier visit.
    Evidence keys identify actual trial and probe rows in the calling experiment.
    """
    axes = physical_axes(inputs), physical_axes(outputs)
    x, y = array64(settings), array64(measured)
    n = len(axes[0])
    rows = 4*n+1
    paths, keys = tuple(branches), tuple(evidence)
    if len(paths) != rows or paths[0] is None or any(p != paths[0] for p in paths):
        raise ValueError("Require one common measured path at both perturbation scales")
    if (x.shape != (rows, n) or y.shape != (rows, len(axes[1]))
            or len(keys) != rows or len(set(keys)) != rows or None in keys):
        raise ValueError("Align settings, outputs and unique evidence keys with every probe")
    h = np.diag(x[1+n:1+2*n] - x[1:1+n])/2
    expected = probe_offsets(h)
    actual = x-x[0]
    # A few ulps of the reference can still be a large fraction of a half step.
    rounding = 4*np.spacing(np.maximum(abs(x), abs(x[0])))
    limit = np.minimum(rounding, np.sqrt(np.finfo(float).eps)*abs(expected))
    if np.any(abs(actual-expected) > limit):
        raise ValueError("Require symmetric independent probes at full and half steps")
    minus, plus, hm, hp = np.split(y[1:].T, 4, axis=1)
    slopes = central_slopes(steps=h, minus=minus, plus=plus, half_minus=hm, half_plus=hp)
    return ProbeResponse(*axes, immutable(x[0]), immutable(y[0]), immutable(h), slopes, paths[0], keys)


class LocalTransfer(NamedTuple):
    """On the resolved span only. Columns of directions are in scaled incident coordinates."""
    directions: np.ndarray
    gains: np.ndarray
    singular_values: np.ndarray
    residual: np.ndarray
    scales: np.ndarray
    consistent: bool

    @property
    def matrix(self):
        """Return a physical matrix only when the entire incident state is identified."""
        if not self.consistent or self.directions.shape[1] != len(self.scales):
            return None
        return (self.gains @ self.directions.T)/self.scales

    def apply(self, incident_delta, *, span_atol):
        """Do not silently project away the unknown part of a proposed input."""
        x, tol = array64(incident_delta), real64(span_atol)
        if not self.consistent or tol < 0 or x.shape[-1:] != self.scales.shape:
            raise ValueError("Inconsistent local map, scale or incident state")
        z = x/self.scales
        coordinates = z @ self.directions
        if np.any(np.linalg.norm(z-coordinates @ self.directions.T, axis=-1) > tol):
            raise ValueError("Change outside the measured incident span")
        return coordinates @ self.gains.T


def local_transfer(incident, outgoing, *, input_scales, state_scales, rank_tolerance, output_atol):
    """Infer dy from dx for common pure input probes at fixed downstream conditions.

    incident = dx/dp and outgoing = dy/dp. Test the incident null space against
    observed output changes. A small residual is necessary, not independent validation.
    """
    a, b = array64(incident), array64(outgoing)
    p, s, error = map(array64, (input_scales, state_scales, output_atol))
    tol = real64(rank_tolerance)
    if (a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or not 0 < tol < 1
            or p.shape != (a.shape[1],) or b.shape[1] != len(p) or s.shape != (len(a),)
            or error.shape != (len(b),) or np.any(error < 0) or np.any(p <= 0) or np.any(s <= 0)):
        raise ValueError("Align independent input, incident state and output scales")
    u, sigma, vt = np.linalg.svd(a*p/s[:, None], full_matrices=False)
    keep = sigma > sigma[0]*max(tol, max(a.shape)*np.finfo(float).eps)
    projected = (b*p) @ vt[keep].T
    residual = b*p-projected @ vt[keep]
    ok = bool(np.any(keep) and np.all(abs(residual) <= error[:, None]))
    return LocalTransfer(immutable(u[:, keep]), immutable(projected/sigma[keep]),
                         immutable(sigma), immutable(residual), immutable(s), ok)


def section_maps(start, stop, *, input_scales, state_scales, rank_tolerance, output_atol):
    """Whole and half steps for two measured stations on the same input fan."""
    if (start.inputs != stop.inputs or start.evidence != stop.evidence
            or not np.array_equal(start.reference_input, stop.reference_input)
            or not np.array_equal(start.steps, stop.steps)):
        raise ValueError("Both stations must resolve the same physical probes in the same order")
    return tuple(local_transfer(a, b, input_scales=input_scales, state_scales=state_scales,
                                rank_tolerance=rank_tolerance, output_atol=output_atol)
                 for a, b in zip(start.slopes, stop.slopes, strict=True))


class AcceptanceCondition(NamedTuple):
    """Unit ball after an affine transformation. Scores <= 1 are inside."""
    matrix: np.ndarray
    offset: np.ndarray

    def score(self, coordinates):
        x = array64(coordinates)
        if x.shape[-1:] != (self.matrix.shape[1],):
            raise ValueError("Use the incident axes of the accepted branch")
        return np.sum((x @ self.matrix.T + self.offset)**2, axis=-1)


def pullback(matrix, *, offset, center, normalizer):
    """Substitute y=M x+b into ||N(y-c)|| <= 1, only on the verified domain of M.

    N may select just a few outputs. On a partial transfer use gains and measured
    span coordinates, never a zero-filled map of the full incident space.
    """
    m, b, c, n = map(array64, (matrix, offset, center, normalizer))
    if (m.ndim != 2 or not m.size or not b.shape == c.shape == (len(m),)
            or n.ndim != 2 or n.shape[1] != len(m) or not n.any()):
        raise ValueError("Align downstream center, offset and nonzero acceptance axes")
    return AcceptanceCondition(immutable(n @ m), immutable(n @ (b-c)))


def propagate(matrices, initial, injections):
    """Endpoint contributions from the incident state and each independent output kick.

    Maps may be rectangular. An inferred remainder must not be supplied as a known kick.
    """
    m, start, kicks = tuple(matrices), array64(initial), tuple(injections)
    if not m or len(m) != len(kicks) or start.ndim != 1 or not start.size:
        raise ValueError("One map and independent output kick per ordered interval")
    # Backward multiplication keeps only one downstream matrix, even on a long route.
    downstream = None
    effects = []
    for matrix, kick in reversed(list(zip(m, kicks))):
        a, b = array64(matrix), array64(kick)
        if a.ndim != 2 or not a.size or b.shape != (len(a),):
            raise ValueError("Align every kick with its local output axes")
        effects.append(b if downstream is None else downstream @ b)
        downstream = a if downstream is None else downstream @ a
    return immutable(np.vstack([downstream @ start, *reversed(effects)]))
