"""Mounted optics and replaceable cathode. No source-specific propagation."""
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property

import numpy as np

from ....components.electron_emitter.geometry import HelicalFilament
from ....components.gun_optics.geometry import WehneltOptics
from ....fields.drive import StaticDrive
from ....geometry.placement import Placement
from ....geometry.solids import Cylinder
from ....physics.quantities import real64
from ....physics.species import electron
from ...assembly import Assembly, Mount
from ...measurements import Leg, Location


def transverse(emitter, center_z_m=.0009):
    """Align the midpoint radial direction with +y for either turn parity."""
    sign = (-1)**emitter.turns
    return Placement(((0, 0, 1), (sign, 0, 0), (0, sign, 0)),
                     (-emitter.path.pitch_m*emitter.turns/2, 0., real64(center_z_m)))


def wehnelt_gun(emitter, optics, *, placement, clearance_m=0.):
    """Require the complete emitter envelope inside the cylindrical cup cavity."""
    margin = real64(clearance_m)
    if margin < 0:
        raise ValueError("Negative launch clearance")
    lo, hi = emitter.envelope_m(placement)
    body = emitter.body.placed(placement)
    if isinstance(body.shape, Cylinder):
        # Orthogonal projection of each end disk fits in a disk of the same radius.
        ends = body.placement.position(((0., 0., 0.), (0., 0., body.shape.length_m)))
        radial = max(np.linalg.norm(ends[:, :2], axis=1)) + body.shape.radius_m
    else:
        radial = np.linalg.norm(np.maximum(abs(lo[:2]), abs(hi[:2])))
    if min(optics.ceiling_m-hi[2], lo[2]+optics.skirt_m, optics.cavity_radius_m-radial) <= margin:
        raise ValueError("Emitter envelope does not certify cup clearance")
    return Assembly((Mount("emitter", emitter, placement), Mount("optics", optics)))


@dataclass(frozen=True)
class TransverseGun:
    emitter: HelicalFilament
    optics: WehneltOptics
    center_z_m: float = .0009

    def __post_init__(self):
        if not isinstance(self.emitter, HelicalFilament) or not isinstance(self.optics, WehneltOptics):
            raise ValueError("Expected a helix and Wehnelt optics")
        object.__setattr__(self, "center_z_m", real64(self.center_z_m))

    @cached_property
    def assembly(self):
        return wehnelt_gun(self.emitter, self.optics, placement=transverse(self.emitter, self.center_z_m))

    def optical_axis(self, prefix=""):
        """Only the known channel between apertures. The helical surface has many normals."""
        key = prefix+"/optics" if prefix else "optics"
        if self.optics.anode is None:
            raise ValueError("An external anode needs its own installed reference")
        return Leg(Location(key, type(self.optics), "cup_exit"), Location(key, type(self.optics), "anode_exit"))

    def project_geometry(self, project):
        return replace(self, emitter=project(self.emitter))


@dataclass(frozen=True)
class GunBias:
    """Direct electrode voltages in V, relative to a common reference."""
    filament: float = field(metadata={"unit": "V"})
    wehnelt: float = field(metadata={"unit": "V"})
    anode: float = field(metadata={"unit": "V"})

    def __post_init__(self):
        for name in ("filament", "wehnelt", "anode"):
            object.__setattr__(self, name, real64(getattr(self, name)))

    def channels(self, instance=""):
        prefix = instance + "/" if instance else ""
        return {(prefix + ("emitter" if k == "filament" else "optics"), k): StaticDrive(v)
                for k, v in asdict(self).items()}


@dataclass(frozen=True)
class GunDomain:
    post_anode_drift_m: float
    vacuum_radius_m: float
    bottom_margin_m: float

    def __post_init__(self):
        for name in ("post_anode_drift_m", "vacuum_radius_m", "bottom_margin_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Expected positive vacuum dimensions")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class GunSetup:
    """Stage-specific evidence. Missing bias or temperature stays absent after recovery."""
    design: TransverseGun
    domain: GunDomain
    bias: GunBias | None = None
    temperature_k: float | None = None

    def __post_init__(self):
        if type(self.design) is not TransverseGun or type(self.domain) is not GunDomain:
            raise ValueError("Supply the installed gun and its numerical domain")
        if self.design.optics.anode is None:
            raise ValueError("This transverse reference requires a dedicated anode")
        if self.domain.vacuum_radius_m <= max(self.design.optics.wehnelt_radius_m, self.design.optics.anode.radius_m):
            raise ValueError("Vacuum radius must enclose the electrodes")
        if self.bias is not None and type(self.bias) is not GunBias:
            raise ValueError("Specify all three electrode potentials")
        if self.temperature_k is not None:
            object.__setattr__(self, "temperature_k", real64(self.temperature_k))
            if self.temperature_k <= 0:
                raise ValueError("Expected positive temperature")

    @property
    def drives(self):
        return None if self.bias is None else self.design.assembly.wiring().bind(self.bias.channels())

    def emission_conditions(self):
        if self.bias is None:
            raise ValueError("Missing electrode potentials")
        if self.temperature_k is None:
            raise ValueError("Missing emission temperature")
        return electron(), self.temperature_k, self.bias

    def project_geometry(self, project):
        return project(self.design)


def example_gun():
    return GunSetup(TransverseGun(HelicalFilament(), WehneltOptics()), GunDomain(.003, .010, .001),
                    GunBias(0., -.5, 70.), 2700.)
