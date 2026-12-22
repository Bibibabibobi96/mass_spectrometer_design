"""Frozen fast motion on a two-sided axis. All energies are per absolute charge."""
from dataclasses import dataclass

import numpy as np

from ...analysis.sensitivity import Slopes, central_slopes
from ...physics.axial import speed_scale
from ...physics.quantities import array64, real64
from ...physics.turning import TurningLeg, turning_leg


STRIPE_METRICS = ("fast_period", "slow_gradient", "transverse_field", "supply_response")


@dataclass(frozen=True)
class SampledMirrorPeriod:
    axial_energy_v: float
    negative: TurningLeg
    positive: TurningLeg

    @property
    def turns_m(self):
        return -self.negative.distance_m, self.positive.distance_m

    @property
    def reduced_period_m_v(self):
        return self.negative.period_series[0] + self.positive.period_series[0]

    @property
    def reduced_action_m_sqrt_v(self):
        return self.negative.reduced_action_m_sqrt_v + self.positive.reduced_action_m_sqrt_v

    @property
    def period_series(self):
        return tuple(a+b for a, b in zip(self.negative.period_series, self.positive.period_series, strict=True))

    def period_s(self, species):
        return 2*self.reduced_period_m_v/speed_scale(species)

    def action_j_s(self, species):
        return 2*abs(species.charge_c)*self.reduced_action_m_sqrt_v/speed_scale(species)

    def clearance_m(self, turning_bands_m):
        bands = array64(turning_bands_m)
        if bands.shape != (2, 2) or np.any(bands[:, 0] >= bands[:, 1]) or not bands[0, 1] < 0 < bands[1, 0]:
            raise ValueError("Require one ordered turning band on each side")
        return tuple(float(min(z-lo, hi-z)) for z, (lo, hi) in zip(self.turns_m, bands, strict=True))


def sampled_period(z_m, ez_v_m, axial_energy_v, *, order=0):
    """Supply sign(q)*E_z. Zero is the common section, never the assumed symmetry plane."""
    z, field, energy = array64(z_m), array64(ez_v_m), real64(axial_energy_v)
    if (z.ndim != 1 or len(z) < 3 or field.shape != z.shape or np.count_nonzero(z == 0) != 1
            or not z[0] < 0 < z[-1] or np.any(np.diff(z) <= 0)):
        raise ValueError("Invalid sampled mirror axis")
    mid = int(np.flatnonzero(z == 0)[0])
    return SampledMirrorPeriod(energy,
        turning_leg(-z[mid::-1], field[mid::-1], energy, order=order),
        turning_leg(z[mid:], -field[mid:], energy, order=order))


@dataclass(frozen=True)
class PeriodBand:
    reference: SampledMirrorPeriod
    samples: tuple[SampledMirrorPeriod, ...]
    relative_change: tuple[float, ...]
    relative_remainder: tuple[float, ...]


def period_band(z_m, ez_v_m, reference_v, energies_v, *, order):
    """Exact residuals on the supplied nodes. The series only describes the local branch."""
    ref = sampled_period(z_m, ez_v_m, reference_v, order=order)
    energies = array64(energies_v)
    if energies.ndim != 1 or not len(energies) or np.any(np.diff(energies) <= 0):
        raise ValueError("Supply increasing band energies")
    samples = tuple(sampled_period(z_m, ez_v_m, e) for e in energies)
    exact = np.array([s.reduced_period_m_v for s in samples])
    approx = np.polynomial.polynomial.polyval(energies-ref.axial_energy_v, ref.period_series)
    return PeriodBand(ref, samples, tuple(map(float, exact/ref.reduced_period_m_v-1)),
                      tuple(map(float, (exact-approx)/ref.reduced_period_m_v)))


@dataclass(frozen=True)
class MirrorResponse:
    controls: tuple[str, ...]
    band: PeriodBand
    change_per_v: Slopes
    minimum_clearance_m: float


def voltage_response(z_m, ez_v_m, reference_v, energies_v, *, order, basis_per_m, steps_v,
                     turning_bands_m, clearance_m):
    """Local responses of relative band times, changing one physical supply per column."""
    names = tuple(basis_per_m)
    if not names or not all(isinstance(k, str) and k for k in names) or set(names) != set(steps_v):
        raise ValueError("Require one voltage probe per named signed field response")
    field = array64(ez_v_m)
    steps = [real64(steps_v[key]) for key in names]
    limit = real64(clearance_m)
    if min(steps) <= 0 or limit < 0:
        raise ValueError("Require positive voltage steps and nonnegative minimum clearance")
    band = period_band(z_m, field, reference_v, energies_v, order=order)

    def clearance(result):
        return min(min(s.clearance_m(turning_bands_m)) for s in (result.reference, *result.samples))

    margins = [clearance(band)]

    def sample(factor):
        rows = []
        for key, step in zip(names, steps, strict=True):
            unit = array64(basis_per_m[key])
            if unit.shape != field.shape:
                raise ValueError("Each supply must use the same sampled axis")
            result = period_band(z_m, field+factor*step*unit, reference_v, energies_v, order=0)
            margins.append(clearance(result))
            rows.append(result.relative_change)
        return np.array(rows).T

    response = central_slopes(steps=steps, minus=sample(-1), plus=sample(1),
                              half_minus=sample(-.5), half_plus=sample(.5))
    if min(margins) < limit:
        raise ValueError("Reference or voltage probe violates the mirror turning margin")
    return MirrorResponse(names, band, response, min(margins))
