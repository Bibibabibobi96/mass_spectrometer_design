"""Adiabatic diagnostics for an ideal RF multipole, never an instantaneous field."""

import numpy as np

from ...fields.drive import RFDrive
from ...fields.multipole import MultipoleField
from ...physics.kinematics import rf_pseudopotential_j


def _carrier(field):
    drive = field.drive
    if (type(drive) is not RFDrive or type(drive.amplitude_v) is not float
            or type(drive.frequency_hz) is not float or drive.stop_s is not None):
        raise ValueError("Require one continuous fixed-amplitude, fixed-frequency RF mode")
    if field.additional:
        raise ValueError("A single spatial mode is required")
    return drive


def effective_energy_j(field: MultipoleField, species, position_m):
    drive = _carrier(field)
    peak = drive.amplitude_v*field.unit_electric_per_m(position_m)
    return rf_pseudopotential_j(species, peak, drive.frequency_hz)


def effective_force_n(field: MultipoleField, species, position_m):
    energy = effective_energy_j(field, species, position_m)
    x, y, z = field.placement.local_position(position_m)
    dilation = field.harmonic_scale(x, y, z)[1]
    force = 2*field.order*energy*np.array(dilation)
    if energy and field.order > 1:
        force -= 2*(field.order-1)*energy*np.array((x, y, 0.))/(x*x+y*y)
    return field.placement.vector(force)


def adiabaticity(field, species, radius_m):
    """Local ideal single-mode diagnostic. No universal stability threshold."""
    from ...physics.quantities import array64
    wave, n, r = _carrier(field), field.order, field.radius_m
    u = array64(radius_m)/r
    if field.slope or n < 2 or np.any((u < 0) | (u > 1)):
        raise ValueError("Specify multipole order >=2 and radii inside the reference aperture")
    return (2*n*(n-1)*abs(species.charge_to_mass_c_kg)*wave.amplitude_v
            /(2*np.pi*wave.frequency_hz*r)**2*u**(n-2))


def turning_radius_m(field, species, transverse_energy_j):
    """Zero angular momentum. None if the turning radius exceeds the ideal aperture."""
    from ...physics.quantities import real64
    energy = real64(transverse_energy_j)
    depth = depth_j(field, species)
    if energy < 0:
        raise ValueError("Negative energy")
    return field.radius_m*(energy/depth)**(1/(2*field.order-2)) if energy <= depth else None


def depth_j(field, species):
    """Formal ideal value at the aperture, not a measured barrier."""
    wave = _carrier(field)
    if field.slope or field.order < 2 or not wave.amplitude_v or not species.charge_c:
        raise ValueError("No ideal restoring RF force")
    return rf_pseudopotential_j(species, (field.order*wave.amplitude_v/field.radius_m, 0., 0.),
                                wave.frequency_hz)
