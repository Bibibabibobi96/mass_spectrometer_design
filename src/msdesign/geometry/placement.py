"""Rigid placement by right-handed rotation and translation."""

from dataclasses import dataclass, field

import numpy as np

from ..physics.quantities import array64, immutable, real64, vector


# Extrude a local (y, z) profile along the positive x axis.
YZ_TO_X = ((0, 0, 1), (1, 0, 0), (0, 1, 0))


def xyz(values, *, allow_absent=False):
    """One or more Cartesian triples. Only an explicit absent sample can be all NaN."""
    points = array64(values, allow_missing=allow_absent)
    if points.shape[-1:] != (3,):
        raise ValueError("Last dimension must have three components")
    if allow_absent and not np.all(np.isfinite(points).all(axis=-1) | np.isnan(points).all(axis=-1)):
        raise ValueError("Missing state requires a full NaN triple")
    return points


def project(values, axes):
    """Use the same three-term dot product for a single vector and every tile size."""
    if values.ndim == 1:
        return values @ axes
    result = values[..., None, :] @ axes
    return result[..., 0] if result.ndim == values.ndim else result[..., 0, :]


def projection_roundoff(values, axes, origin=0.):
    """Include cancellation in a rotated axis itself, excluding unrelated coordinates."""
    scale = np.abs(np.asarray(values, dtype=float)) + np.abs(origin)
    return 8*np.finfo(float).eps * project(scale, np.not_equal(axes, 0.))


def scale_factor(value):
    ratio = real64(value)
    if ratio <= 0:
        raise ValueError("Scale must be positive")
    return ratio


def scale_points(positions_m, *, factor, origin_m=(0., 0., 0.)):
    origin = np.asarray(vector(origin_m, 3))
    return origin + scale_factor(factor) * (xyz(positions_m) - origin)


def unit_vector(values):
    direction = vector(values, 3)
    if not np.isclose(np.linalg.norm(direction), 1., atol=1e-12, rtol=0.):
        raise ValueError("Expected unit direction")
    return direction


@dataclass(frozen=True, eq=False)
class Placement:
    """Map local coordinates into the parent frame. The default is identity."""
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation_m: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        rotation = array64(self.rotation)
        translation = array64(self.translation_m)
        if (rotation.shape != (3, 3) or translation.shape != (3,)
                or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-12)
                or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-12)):
            raise ValueError("Pose requires right-handed orthogonal rotation and finite translation")
        object.__setattr__(self, "rotation", immutable(rotation))
        object.__setattr__(self, "translation_m", immutable(translation))

    def __eq__(self, other):
        if not isinstance(other, Placement):
            return NotImplemented
        return (np.array_equal(self.rotation, other.rotation)
                and np.array_equal(self.translation_m, other.translation_m))

    def __hash__(self):
        return hash((tuple(self.rotation.flat), tuple(self.translation_m)))

    def position(self, values, *, allow_absent=False):
        return project(xyz(values, allow_absent=allow_absent), self.rotation.T) + self.translation_m

    def vector(self, values):
        return project(xyz(values), self.rotation.T)

    def local_position(self, values, *, allow_absent=False):
        return project(xyz(values, allow_absent=allow_absent) - self.translation_m, self.rotation)

    def local_roundoff_m(self, values):
        return projection_roundoff(values, self.rotation, self.translation_m)

    def local_vector(self, values, *, allow_absent=False):
        return project(xyz(values, allow_absent=allow_absent), self.rotation)

    def compose(self, child):
        """Apply the child's placement first, then this placement."""
        return Placement(self.rotation @ child.rotation, self.position(child.translation_m))

    def separation(self, other):
        """Origin distance, directed Z-axis angle and optional parallel XY-plane gap (SI)."""
        delta = other.translation_m - self.translation_m
        a, b = self.rotation[:, 2], other.rotation[:, 2]
        sine = np.linalg.norm(np.cross(a, b))
        return (float(np.linalg.norm(delta)), float(np.arctan2(sine, a @ b)),
                float(abs(delta @ a)) if sine <= 32*np.finfo(float).eps else None)

    def require_translation(self):
        if not np.array_equal(self.rotation, np.eye(3)):
            raise ValueError("Translation only, instance rotation cannot be ignored")
        return self.translation_m



def align(local, target, *, gap_m=0., lateral_m=(0., 0.), roll_rad=0., opposed=False):
    """Offsets and roll use target axes. Opposed faces turn about the rolled Y axis."""
    if type(opposed) is not bool:
        raise ValueError("Choose parallel or opposed axes")
    gap, angle = real64(gap_m), real64(roll_rad)
    x, y = vector(lateral_m, 2)
    c, s = np.cos(angle), np.sin(angle)
    sign = -1. if opposed else 1.
    basis = target.rotation @ [[sign*c, -s, 0.], [sign*s, c, 0.], [0., 0., sign]] @ local.rotation.T
    return Placement(basis, target.position((x, y, gap)) - basis @ local.translation_m)
