"""Adiabatic diagnostics for an ideal RF multipole, never an instantaneous field."""

import numpy as np

from ...fields.drive import RFDrive
from ...fields.multipole import MultipoleField
from ...physics.kinematics import rf_pseudopotential_j


def effective_energy_j(field: MultipoleField, species, position_m):
    drive = field.drive
    if (type(drive) is not RFDrive or type(drive.amplitude_v) is not float
            or type(drive.frequency_hz) is not float or drive.stop_s is not None):
        raise ValueError("Require one continuous fixed-amplitude, fixed-frequency RF mode")
    peak = drive.amplitude_v*field.unit_electric_per_m(position_m)
    return rf_pseudopotential_j(species, peak, drive.frequency_hz)


def effective_force_n(field: MultipoleField, species, position_m):
    energy = effective_energy_j(field, species, position_m)
    x, y, _ = field.placement.local_position(position_m)
    if not energy or field.order == 1:
        return np.zeros(3)
    return -2*(field.order-1)*energy*field.placement.vector((x, y, 0.))/(x*x+y*y)
