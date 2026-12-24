"""Static axisymmetric vacuum on a forward, nonrelativistic reference branch."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from ...analysis.optics.rays import RayMap, drift
from ...physics.quantities import array64, immutable, real64


@dataclass(frozen=True, eq=False)
class AxisPotential:
    """Known axis in local +z. Use measured Ez when available, otherwise interpolate V."""
    z_m: np.ndarray
    potential_v: np.ndarray
    electric_v_m: np.ndarray | None = None

    def __post_init__(self):
        z, v = map(array64, (self.z_m, self.potential_v))
        if z.ndim != 1 or len(z) < 2 or v.shape != z.shape or np.any(np.diff(z) <= 0):
            raise ValueError("Specify increasing z and aligned potentials")
        if self.electric_v_m is None:
            field = -CubicSpline(z, v-v[0])(z, 1)
        else:
            field = array64(self.electric_v_m)
            if field.shape != z.shape:
                raise ValueError("Specify one axial field per potential")
        for key, data in zip(("z_m", "potential_v", "electric_v_m"), (z, v, field), strict=True):
            object.__setattr__(self, key, immutable(data))

    def shifted(self, response, delta_v):
        """Response is the change for +1 V on one independent control at identical stations."""
        if not np.array_equal(self.z_m, response.z_m):
            raise ValueError("Different axis stations")
        step = real64(delta_v)
        return AxisPotential(self.z_m, self.potential_v+step*response.potential_v,
                             self.electric_v_m+step*response.electric_v_m)


def aperture_power_per_m(species, *, energy_j, before_v_m, after_v_m):
    """Thin-hole approximation at fixed on-axis kinetic energy, Ez positive downstream."""
    energy, left, right = map(real64, (energy_j, before_v_m, after_v_m))
    if energy <= 0:
        raise ValueError("Require positive kinetic energy")
    return species.charge_c*(right-left)/(4*energy)


class TurningPoint(ValueError):
    """The specified profile has no strictly forward reference trajectory."""


def paraxial(axis, species, *, entrance_energy_j, rtol=1e-10):
    """Picht integration on normalized length. Restore physical slopes even inside fields."""
    energy, tol = map(real64, (entrance_energy_j, rtol))
    if energy <= 0 or not 1e-13 <= tol < 1:
        raise ValueError("Require forward energy and a resolvable integration tolerance")
    z, v, field = axis.z_m, axis.potential_v, axis.electric_v_m
    length = z[-1]-z[0]
    t = (z-z[0])/length
    charge = species.charge_c
    k = 1.-(charge/energy)*(v-v[0])
    dk = (charge/energy)*length*field
    profile = CubicHermiteSpline(t, k, dk, extrapolate=False)
    extrema = profile.derivative().roots(extrapolate=False)
    if min(k) <= 0 or np.any(profile(extrema[np.isfinite(extrema)]) <= 0):
        raise TurningPoint("Turning or stopped reference particle inside the specified profile")
    if np.all(dk == 0) and np.all(k == 1):
        return drift(length)

    def equation(t, state):
        q = (3/16)*(profile(t, 1)/profile(t))**2
        return state[2], state[3], -q*state[0], -q*state[1]

    # The columns start from (x, length * slope) = (1,0) and (0,1).
    state = (1., 0., dk[0]/4, 1.)
    # K'' can jump at Hermite knots. A size limit alone still allows straddling a knot.
    for left, right in zip(t, t[1:]):
        result = solve_ivp(equation, (left, right), state, method="DOP853",
                           first_step=right-left, rtol=tol, atol=tol*.01)
        if not result.success:
            raise ArithmeticError(result.message)
        state = result.y[:, -1]
    a, b, c, d = state/k[-1]**.25
    g = dk[-1]/(4*k[-1])
    return RayMap(a, b*length, (c-g*a)/length, d-g*b)
