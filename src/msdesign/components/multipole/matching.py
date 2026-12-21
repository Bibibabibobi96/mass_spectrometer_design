"""Single-mode guide estimates in the local transported frame. SI throughout."""

from math import sqrt

from ...physics.quantities import integer, real64
from .effective import depth_j


def peak_for_q_v(species, *, aperture_m, frequency_hz, abs_q):
    from .stability import _factor
    q = real64(abs_q)
    if q < 0:
        raise ValueError("Specify a nonnegative q magnitude")
    return q/abs(_factor(species, aperture_m, frequency_hz))


def peak_for_depth_v(species, *, order, aperture_m, frequency_hz, energy_j):
    from math import tau
    r, f, u = map(real64, (aperture_m, frequency_hz, energy_j))
    n = integer(order)
    if n < 2 or u < 0 or min(r, f) <= 0 or not species.charge_c:
        raise ValueError("Invalid depth, geometry, species or frequency")
    return 2*tau*f*r*sqrt(species.mass_kg*u)/(n*abs(species.charge_c))


def bend_offset_m(field, species, *, axial_energy_j, bend_radius_m):
    """Leading small-curvature balance. None if no equilibrium inside the aperture."""
    energy, radius = real64(axial_energy_j), real64(bend_radius_m)
    if energy < 0 or radius <= field.radius_m:
        raise ValueError("Require nonnegative axial energy and an open bend")
    power = 2*field.order-2
    fraction = 2*energy*field.radius_m/(power*depth_j(field, species)*radius)
    return field.radius_m*fraction**(1/(power-1)) if fraction < 1 else None


def bend_reference(x_m, y_m, *, order, aperture_m, bend_radius_m, angle_rad=0.):
    """Normalized first-order Dirichlet solution, x outward from the bend center."""
    from ...physics.quantities import circle_direction
    n, r, radius = integer(order), real64(aperture_m), real64(bend_radius_m)
    w = complex(real64(x_m), real64(y_m))/r
    if n < 2 or radius <= r or abs(w) > 1+1e-15:
        raise ValueError("Outside circular bend reference")
    phase = complex(*circle_direction(-n*real64(angle_rad)))
    correction = r/(4*radius)*(1-abs(w)**2)*w**(n-1)
    return (phase*(w**n+correction)).real


def compressed_energy_j(transverse_energy_j, *, entrance_m, exit_m):
    """Slow self-similar action estimate at constant RF, no collisions or clipping."""
    u, r, s = map(real64, (transverse_energy_j, entrance_m, exit_m))
    if u < 0 or min(r, s) <= 0:
        raise ValueError("Specify positive apertures and nonnegative energy")
    return u*(r/s)**2
