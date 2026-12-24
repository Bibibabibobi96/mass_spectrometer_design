"""Time maps of x'' + k(t) x = 0. No aperture or material is implied."""

from math import cos, cosh, sin, sinh, sqrt

import numpy as np

from ..physics.quantities import real64


def constant_map(k_s2, duration_s):
    k, t = real64(k_s2), real64(duration_s)
    w = sqrt(abs(k))
    if not w:
        return np.array([[1., t], [0., 1.]])
    c, s = (cos(w*t), sin(w*t)) if k > 0 else (cosh(w*t), sinh(w*t))
    return np.array([[c, s/w], [-k*s/w, c]])


def linear_map(drive, *, scale_s2_v, start_s, stop_s, max_step_s, piecewise_constant=False):
    """Propagate (x, v) from two basis states. Resolve jumps from within each interval."""
    start, stop, h, k = map(real64, (start_s, stop_s, max_step_s, scale_s2_v))
    if stop < start or h <= 0:
        raise ValueError("Forward time interval and positive step required")
    times = (start, *(x for x in drive.breaks_s if start < x < stop), stop)
    result = np.eye(2)
    for left, right in zip(times, times[1:]):
        if right == left:
            continue
        dt = right-left
        if piecewise_constant:
            step = constant_map(k*drive.voltage_v(left), dt)
        else:
            from scipy.integrate import solve_ivp

            # Dimensionless local time keeps position and scaled velocity comparable.
            def ode(u, y):
                t = min(left+dt*u, np.nextafter(right, left))
                a = -dt*dt*k*drive.voltage_v(t)
                return y[2], y[3], a*y[0], a*y[1]

            sol = solve_ivp(ode, (0., 1.), (1., 0., 0., 1.), method="DOP853",
                            max_step=h/dt, rtol=2e-12, atol=2e-14)
            if not sol.success:
                raise ArithmeticError(sol.message)
            step = sol.y[:, -1].reshape(2, 2)*[[1., dt], [1/dt, 1.]]
        result = step @ result
    if not np.isfinite(result).all():
        raise ArithmeticError("Unresolved linear motion")
    return result
