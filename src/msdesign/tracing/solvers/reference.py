"""Independent numerical checks of piecewise axial motion using local elapsed time."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .axial import propagate


def _advance(start, acceleration, edge, deadline, planes):
    """Integrate up to the first velocity zero before bracketing spatial roots.

    A large trial step can span both visits to the same plane. Only the monotone
    part through the first turn is a valid bracket, even for the zone boundary.
    """
    z, vz = start.position_m[2], start.velocity_m_s[2]
    sign = np.sign(vz or acceleration)

    def derivative(_, y):
        return (*y[3:], 0., 0., acceleration)

    def turn(_, y):
        return y[5]

    turn.terminal = True
    y0 = (0., 0., 0., *start.velocity_m_s)
    can_turn = vz*acceleration < 0
    solution = solve_ivp(derivative, (0., deadline-start.time_s), y0, method="DOP853",
                         events=turn if can_turn else None, dense_output=True,
                         rtol=2e-12, atol=(1e-14,)*3+(1e-9,)*3)
    if not solution.success:
        raise ArithmeticError(f"Axial integration failed {solution.message}")
    dt = solution.t[-1]
    y = solution.y[:, -1]
    eps = 16 * np.finfo(float).eps
    turning = can_turn and (solution.status == 1 or abs(y[5]) <= eps*abs(vz))
    if turning and deadline-start.time_s-dt <= eps*dt:
        dt = deadline-start.time_s
    travel = y[2]

    def arrival(target):
        delta = target-z
        if sign*delta <= 0:
            return None
        # A floating point enclosure of the computed endpoint, not a geometric tolerance.
        residual = sign*(travel-delta)
        bound = eps*(abs(travel)+abs(delta)+abs(z))
        if residual < -bound:
            return None
        if residual <= bound:
            return dt
        return brentq(lambda t: solution.sol(t)[2]-delta, 0., solution.t[-1], xtol=1e-30)

    def state(t):
        values = solution.sol(min(t, solution.t[-1]))
        if turning and t == dt:
            values[5] = 0.
        return values[:3]+start.position_m, values[3:]

    reach = arrival(edge)
    end = dt if reach is None else reach
    point, velocity = state(end)
    if reach is not None:
        point[2] = edge
    crossings = []
    for i, plane in enumerate(planes):
        if sign*(plane.z_m-edge) > 0:
            continue
        elapsed = arrival(plane.z_m)
        if elapsed is None or elapsed > end:
            continue
        p, v = state(elapsed)
        p[2] = plane.z_m
        if sign*v[2] > 0:
            crossings.append((elapsed, i, p, v))
    return end, point, velocity, crossings


def trace_axial_reference(source, field, *, planes=(), stop_s=None, duration_s=None,
                          end_electrodes=(), stop_on=None, trial=None):
    """DOP853 motion and bracketed crossings with the same contract as trace_axial."""
    return propagate(source, field, planes, stop_s, duration_s, end_electrodes, stop_on,
                     advance=_advance, method="axial_dop853_v2", trial=trial)
