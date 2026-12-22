"""Mounted optics and replaceable cathode. No source-specific propagation."""
from dataclasses import asdict, dataclass

import numpy as np

from ....components.electron_emitter.geometry import HelicalFilament
from ....components.gun_optics.geometry import Anode, WehneltOptics
from ....fields.drive import StaticDrive
from ....geometry.placement import Placement
from ....physics.quantities import real64
from ....physics.species import electron
from ...assembly import Assembly, Mount


def transverse(emitter, center_z_m=.0009):
    """Align the midpoint radial direction with +y for either turn parity."""
    sign = (-1)**emitter.turns
    return Placement(((0, 0, 1), (sign, 0, 0), (0, sign, 0)),
                     (-emitter.pitch_m*emitter.turns/2, 0., real64(center_z_m)))


def wehnelt_gun(emitter, optics, *, placement, clearance_m=0.):
    """Require the complete emitter envelope inside the cylindrical cup cavity."""
    margin = real64(clearance_m)
    if margin < 0:
        raise ValueError("Negative launch clearance")
    lo, hi = emitter.envelope_m(placement)
    radial = np.linalg.norm(np.maximum(abs(lo[:2]), abs(hi[:2])))
    if min(optics.ceiling_m-hi[2], lo[2]+optics.skirt_m, optics.cavity_radius_m-radial) <= margin:
        raise ValueError("Emitter envelope or offset fails cup clearance")
    return Assembly((Mount("emitter", emitter, placement), Mount("optics", optics)))


@dataclass(frozen=True)
class GunBias:
    """Direct electrode voltages in V, relative to a common reference."""
    filament: float
    wehnelt: float
    anode: float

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
    emitter: HelicalFilament
    optics: WehneltOptics
    domain: GunDomain
    bias: GunBias | None = None
    temperature_k: float | None = None

    def __post_init__(self):
        if self.optics.anode is None:
            raise ValueError("This transverse reference requires a dedicated anode")
        if self.domain.vacuum_radius_m <= max(self.optics.wehnelt_radius_m, self.optics.anode.radius_m):
            raise ValueError("Vacuum radius must enclose the electrodes")
        if self.bias is not None and type(self.bias) is not GunBias:
            raise ValueError("Specify all three electrode potentials")
        if self.temperature_k is not None:
            object.__setattr__(self, "temperature_k", real64(self.temperature_k))
            if self.temperature_k <= 0:
                raise ValueError("Expected positive temperature")

    def assembly(self):
        return wehnelt_gun(self.emitter, self.optics, placement=transverse(self.emitter))

    def snapshot(self, stage):
        model = {"stage": stage, "emitter": asdict(self.emitter), "optics": asdict(self.optics), "domain": asdict(self.domain), "materials": {"filament": self.emitter.material},
                 "helix_axis": "+x", "beam_axis": "+z"}
        if stage in ("electrostatics", "emission"):
            if self.bias is None:
                raise ValueError("Missing electrode potentials")
            model["potentials_v"] = asdict(self.bias)
            model["vacuum_permittivity_relative"] = 1.0
        if stage == "emission":
            if self.temperature_k is None:
                raise ValueError("Missing emission temperature")
            model["emission"] = {"body": "filament", "region": "lateral", "direction": "outward",
                                 "temperature_k": self.temperature_k, "species": asdict(electron()),
                                 "weighting": "unweighted_test_particles",
                                 "collection": "independent_contact_required"}
        elif stage not in ("geometry", "electrostatics"):
            raise ValueError("Unknown gun construction stage.")
        return model

    @classmethod
    def from_snapshot(cls, data):
        bias = GunBias(**data["potentials_v"]) if "potentials_v" in data else None
        optics = dict(data["optics"])
        model = cls(HelicalFilament(**data["emitter"]), WehneltOptics(anode=Anode(**optics.pop("anode")), **optics),
                    GunDomain(**data["domain"]), bias,
                    data.get("emission", {}).get("temperature_k"))
        if data != model.snapshot(data["stage"]):
            raise ValueError("Stored gun stage contradicts its construction parameters.")
        return data["stage"], model


def example_gun():
    return GunSetup(HelicalFilament(), WehneltOptics(), GunDomain(.003, .010, .001), GunBias(0., -.5, 70.), 2700.)
