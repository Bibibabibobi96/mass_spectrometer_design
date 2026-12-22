"""Declared scalar potential relations. Diagnostics never modify the applied field."""

from dataclasses import dataclass
from math import fsum
from typing import NamedTuple, get_args

import numpy as np

from ..geometry.electrodes import members
from ..geometry.placement import xyz
from ..geometry.symmetry import Isometry, box_correspondence
from ..physics.quantities import array64, integer, real64
from .drive import Drive, RFDrive, StaticDrive
from .wiring import Connection, DriveTable, Wiring


class Assessment(NamedTuple):
    status: str
    reason: str


def _require_pairs(transform, shift, t, u, p, q):
    if (p.shape != q.shape or not np.array_equal(t+shift, u) or shift and np.any(t == u)
            or not (np.array_equal(transform.position(p), q) or transform.matches(p, q))):
        raise ValueError("Mismatched symmetry points or times")


def mapped_residual(original, mapped, transform, *, sign=1, shift_s=0., offset=None):
    """Signed discrepancies at mapped sites. B is axial, E polar. No boundary proof."""
    t, u = (np.broadcast_to(x.time_s, x.status.shape) for x in (original, mapped))
    p, q = original.positions_m, mapped.positions_m
    sign, shift = integer(sign), real64(shift_s)
    if (sign not in (-1, 1) or original.quantity != mapped.quantity
            or original.condition != mapped.condition or original.source != mapped.source
            or original.side != mapped.side):
        raise ValueError("Check sign, condition, quantity, stage and side")
    _require_pairs(transform, shift, t, u, p, q)
    if original.quantity == "potential_v":
        expected = sign*original.values + (offset.voltage_v(t) if offset is not None else 0.)
    else:
        if offset is not None:
            raise ValueError("A voltage offset applies only to scalar potential")
        r = transform.matrix
        if original.quantity == "magnetic_t" and np.linalg.det(r) < 0:
            sign *= -1
        expected = sign*(original.values @ r.T)
    return mapped.values-expected


def symmetry_parts(original, mapped, transform, *, sign=1, offset=None):
    """Matching and breaking components in original axes, for a same-time involution."""
    r, d = transform.matrix, transform.translation_m
    # Rotating an off-origin axis twice incurs roundoff in both products.
    # Scale the closure check with the translation, never a fixed length tolerance.
    if (not np.allclose(r@r, np.eye(3), atol=2e-14, rtol=0.)
            or np.linalg.norm(r@d+d) > 2e-14*np.linalg.norm(d)):
        raise ValueError("A two-part decomposition requires an involution")
    if offset is not None and sign != -1 and np.any(offset.voltage_v(original.time_s) != 0.):
        raise ValueError("Only a potential reversal admits a common offset under an involution")
    residual = mapped_residual(original, mapped, transform, sign=sign, offset=offset)
    if original.quantity != "potential_v":
        residual = residual @ r
        if original.quantity == "magnetic_t" and np.linalg.det(r) < 0:
            sign *= -1
    breaking = -sign*residual/2
    return original.values-breaking, breaking


@dataclass(frozen=True)
class PotentialSymmetry:
    """V(Tx,t+shift) = offset(t) + sign*V(x,t). Only applies to potential-derived E."""

    transform: Isometry
    sign: int
    offset: Drive = StaticDrive(0.)
    shift_s: float = 0.

    def __post_init__(self):
        if type(self.transform) is not Isometry or integer(self.sign) not in (-1, 1):
            raise ValueError("Specify spatial isometry and potential sign")
        if type(self.offset) not in get_args(Drive):
            raise ValueError("Specify offset waveform explicitly")
        object.__setattr__(self, "sign", int(self.sign))
        object.__setattr__(self, "shift_s", real64(self.shift_s))

    def residuals(self, time_s, position_m, potential_v, electric_v_m, *,
                  mapped_time_s, mapped_position_m, mapped_potential_v, mapped_electric_v_m):
        """Return signed voltage and vector discrepancies for corresponding raw samples."""
        t, other = array64(time_s), array64(mapped_time_s)
        p, q = xyz(position_m), xyz(mapped_position_m)
        v, u = array64(potential_v), array64(mapped_potential_v)
        e, f = xyz(electric_v_m), xyz(mapped_electric_v_m)
        if (p.shape != q.shape or t.shape != other.shape or v.shape != u.shape
                or e.shape != f.shape or e.shape != v.shape+(3,)
                or t.shape+p.shape[:-1] != v.shape):
            raise ValueError("Align time, probe and vector dimensions")
        _require_pairs(self.transform, self.shift_s, t, other, p, q)
        offset = np.asarray(self.offset.voltage_v(t)).reshape(t.shape+(1,)*(p.ndim-1))
        return u-(offset+self.sign*v), f-self.sign*(e @ self.transform.matrix.T)

    def fixed_point_force_residual_v_m(self, position_m, source_v_m, applied_v_m):
        """Compare against the field entering the projection, after any gradient recovery."""
        p, source, applied = xyz(position_m), xyz(source_v_m), xyz(applied_v_m)
        r = self.transform.matrix
        if (self.shift_s or not np.array_equal(r @ r, np.eye(3))
                or not self.transform.matches(p, p)):
            raise ValueError("Require a same-time involution at fixed probe positions")
        if source.shape != applied.shape or source.shape[-p.ndim:] != p.shape:
            raise ValueError("Align source and applied fields to the same probes and times")
        return applied-.5*(source+self.sign*(source @ r.T))

    def check_vacuum_box(self, geometry, drives, *, domain, outer_boundary):
        """Only for prescribed conductors in homogeneous, charge-free electrostatics."""
        if outer_boundary != "zero_charge":
            return Assessment("unproved", "Unsupported outer boundary")
        if type(drives) not in (Wiring, DriveTable):
            raise TypeError("Supply independent wiring or a bound drive table")
        wiring = drives if type(drives) is Wiring else drives.wiring
        rows = (wiring.rows if wiring else
                {k: Connection(0., {k: 1.}) for k in drives.groups})
        if rows.keys() != {(name, e.group) for name, e in members(geometry)}:
            return Assessment("unproved", "Electrode groups do not match model inputs")
        pairs = box_correspondence(geometry, domain, self.transform)
        if pairs is None:
            return Assessment("unproved", "Unsupported or ambiguous solid, placement or domain")
        if not pairs:
            return Assessment("broken", "Outer box or installed solids do not correspond")
        if type(self.offset) is not StaticDrive:
            return Assessment("unproved", "Time-dependent offset requires independent evidence")
        unknown = None
        for a, b in dict.fromkeys(pairs):
            status = self._row_status(rows[a], rows[b], drives)
            if status == "broken":
                return Assessment(status, f"Voltage relation fails for {a} and {b}")
            if status == "unproved":
                unknown = Assessment(status, f"Cannot establish drive identity for {a} and {b}")
        return unknown or Assessment("confirmed", "Vacuum box and all prescribed electrode responses")

    def _row_status(self, a, b, drives):
        terms = [b.offset_v, -self.sign*a.offset_v, -self.offset.amplitude_v]
        unknown = False
        for key in a.gains.keys() | b.gains.keys():
            left, right = self.sign*a.gains.get(key, 0.), b.gains.get(key, 0.)
            if type(drives) is Wiring:
                if self.shift_s:
                    unknown = True
                elif left != right:
                    return "broken"
                continue
            drive = drives.channels[key]
            if type(drive) is StaticDrive:
                terms.append((right-left)*drive.amplitude_v)
                continue
            if self.shift_s:
                if (type(drive) is not RFDrive or drive.stop_s is not None
                        or type(drive.frequency_hz) is not float or type(drive.amplitude_v) is not float):
                    return "unproved"
                half_cycles = 2*drive.frequency_hz*self.shift_s
                if not half_cycles.is_integer():
                    return "unproved"
                right *= (-1)**int(half_cycles)
            if left != right:
                unknown = True
        if unknown:
            return "unproved"
        return "broken" if fsum(terms) else "confirmed"
