"""Explicit, stable document names. No discovery, class paths, expressions or executable input."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from ..assemblies.assembly import Alignment, Assembly, Mount
from ..assemblies.designs.coaxial_oa_tof.housing import FlightTube
from ..assemblies.designs.coaxial_oa_tof.instrument import Instrument, OperatingPoint
from ..assemblies.designs.dual_stripe_mr_tof.geometry import DualStripeAnalyzer, AnalyzerDesign, StripeCut
from ..assemblies.designs.wehnelt_gun.design import GunBias, GunDomain, GunSetup, TransverseGun
from ..assemblies.measurements import Leg, Location
from ..components.collector.collector import FaradayCup, PlanarCollector
from ..components.electron_emitter.emission import Emission
from ..components.electron_emitter.geometry import HelicalFilament, StraightFilament, PlanarCathode
from ..components.electrostatic_deflector.plates import ParallelPlates
from ..components.electrostatic_deflector.sector import ElectricSector
from ..components.electrostatic_lens.electrodes import Ring, RoundLens
from ..components.electrostatic_prism.wedge import RightAnglePrism
from ..components.gun_optics.geometry import Anode, WehneltOptics
from ..components.ion_mirror.gridded.mirror import GriddedMirror
from ..components.ion_mirror.planar_gridless.mirror import Plate, PlanarGridlessMirror
from ..components.ion_processor.electrodes import Extraction
from ..components.ion_processor.geometry import Rectilinear
from ..components.ionization_cell.crossed import CrossedCell
from ..components.ionization_cell.geometry import AperturedTube
from ..components.ionization_cell.ionization import VolumeSource, ConstantLoss, PrimaryStudy
from ..components.magnetic_deflector.sector import MagneticSector
from ..components.microchannel_plate.plate import Channels, MicrochannelPlate
from ..components.multipole.electrodes import RodChange, Multipole
from ..components.multipole.layout import Segment
from ..components.multipole.path import AlongPath
from ..components.multipole.profiles import Round, Ellipse, Equipotential
from ..components.multipole.taper import Taper
from ..components.orthogonal_accelerator.acceleration import Accelerator
from ..components.part.part import Part
from ..components.stripe_corrector.corrector import StripeCorrector
from ..components.stripe_corrector.profile import StripeProfile, NormalizedProfile
from ..fields.accuracy import Resolution, Refinement, FieldAccuracy
from ..fields.drive import StaticDrive, PulseDrive, Ramp, SampledDrive, RFDrive, SumDrive, Segments
from ..fields.drive import Sweep as FrequencySweep
from ..fields.timing import Timing, Trigger, Action, Control
from ..fields.weighting import Weighting
from ..fields.wiring import Connection, PhaseLock, Wiring, DriveTable
from ..geometry.centerline import Centerline
from ..geometry.curves import BSplineCurve, Line, Arc, Helix, Polynomial, Path
from ..geometry.electrodes import AxialPotential, Body, Electrode, IdealGrid
from ..geometry.extent import Extent
from ..geometry.measurement import Section
from ..geometry.placement import Placement
from ..geometry.sector import SectorWindow
from ..geometry.shapes import ObservationPlane, RoundSide, RadialSurface, EllipticSide, TorusSide
from ..geometry.solids import Box, Cylinder, EllipticCylinder, Frustum, ConvexPolyhedron, Extrude, Revolve, Sweep, ExactSolid, Moved, Boolean
from ..geometry.stack import AffineLength
from ..measurement.acquisition import Digitizer, Discriminator, ReadoutGroup, Timer
from ..measurement.response import JointResponse, Output, ResponseScope, ResponseTable
from ..measurement.signals import Impulse
from ..particles.release import ParticleRelease
from ..physics.collisions.rates import CrossSection, Channel
from ..physics.gas import Gas
from ..physics.quantities import real64
from ..physics.species import Species
from ..physics.time import SampleClock


@dataclass(frozen=True)
class Adjustment:
    target: tuple[str, ...]
    lower: float
    upper: float
    unit: str

    def __post_init__(self):
        object.__setattr__(self, "target", tuple(self.target))
        if not self.target or not all(self.target) or not self.unit or real64(self.lower) >= real64(self.upper):
            raise ValueError("Specify a target, unit and ordered adjustment interval")


@dataclass(frozen=True)
class Resource:
    """A portable, pinned external object. Never a path to auto-load."""
    name: str
    revision: str
    size: int
    sha256: str

    def __post_init__(self):
        if (not self.name or not self.revision.strip() or type(self.size) is not int or self.size < 0
                or len(self.sha256) != 64 or set(self.sha256) - set("0123456789abcdef")):
            raise ValueError("Expected a named resource with revision, size and digest")


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Contents:
    """Independent, explicitly named items. No implicit inclusion of related work."""
    items: Mapping[str, object]

    def __post_init__(self):
        if not self.items or any(type(k) is not str or not k.strip() for k in self.items):
            raise ValueError("Specify named model contents")
        object.__setattr__(self, "items", _freeze(self.items))

    def select(self, *names):
        if len(set(names)) != len(names):
            raise ValueError("Select distinct items")
        return Contents({k: self.items[k] for k in names})

    def updated(self, **items):
        return Contents(dict(self.items) | items)


# Keys are public scientific identifiers, independent of Python names and file locations.
TYPES = {
    "measurement_section": Section, "measurement_location": Location, "reference_leg": Leg,
    "part": Part,
    "alignment": Alignment,
    "assembly": Assembly, "mount": Mount, "flight_tube": FlightTube, "coaxial_oa_tof": Instrument,
    "coaxial_operating_point": OperatingPoint, "dual_stripe_analyzer": DualStripeAnalyzer,
    "dual_stripe_mr_tof": AnalyzerDesign, "stripe_cut": StripeCut, "gun_bias": GunBias,
    "gun_domain": GunDomain, "gun_setup": GunSetup, "transverse_gun": TransverseGun,
    "response_scope": ResponseScope, "response_table": ResponseTable,
    "weighting": Weighting, "readout_group": ReadoutGroup, "sample_clock": SampleClock,
    "impulse": Impulse, "discriminator": Discriminator, "timer": Timer, "digitizer": Digitizer,
    "joint_response": JointResponse, "response_output": Output,
    "faraday_cup": FaradayCup, "microchannel_plate": MicrochannelPlate,
    "pores": Channels, "axial_potential": AxialPotential,
    "planar_collector": PlanarCollector, "emission": Emission, "helical_filament": HelicalFilament,
    "straight_filament": StraightFilament, "planar_cathode": PlanarCathode,
    "parallel_plates": ParallelPlates, "electric_sector": ElectricSector, "ring": Ring,
    "round_lens": RoundLens, "right_angle_prism": RightAnglePrism, "anode": Anode,
    "wehnelt_optics": WehneltOptics, "crossed_cell": CrossedCell, "apertured_tube": AperturedTube,
    "volume_source": VolumeSource, "constant_loss": ConstantLoss, "primary_study": PrimaryStudy,
    "gridded_mirror": GriddedMirror, "mirror_plate": Plate,
    "planar_gridless_mirror": PlanarGridlessMirror, "processor_extraction": Extraction,
    "rectilinear_processor": Rectilinear, "magnetic_sector": MagneticSector,
    "rod_change": RodChange, "multipole": Multipole, "rod_segment": Segment,
    "along_path": AlongPath, "round_rod": Round, "elliptic_rod": Ellipse,
    "equipotential": Equipotential, "taper": Taper, "accelerator": Accelerator,
    "stripe_corrector": StripeCorrector, "stripe_profile": StripeProfile,
    "normalized_profile": NormalizedProfile, "resolution": Resolution, "refinement": Refinement,
    "field_accuracy": FieldAccuracy, "static_drive": StaticDrive, "pulse_drive": PulseDrive,
    "ramp": Ramp, "sampled_drive": SampledDrive, "rf_drive": RFDrive, "sum_drive": SumDrive,
    "segments": Segments, "timing": Timing, "trigger": Trigger, "control_action": Action,
    "control": Control, "connection": Connection, "phase_lock": PhaseLock, "wiring": Wiring,
    "drive_table": DriveTable, "affine_length": AffineLength, "centerline": Centerline,
    "bspline_curve": BSplineCurve, "line": Line, "arc": Arc, "helix": Helix,
    "polynomial": Polynomial, "curve_path": Path, "body": Body, "electrode": Electrode,
    "ideal_grid": IdealGrid, "extent": Extent, "placement": Placement,
    "sector_window": SectorWindow, "observation_plane": ObservationPlane, "round_side": RoundSide,
    "radial_surface": RadialSurface, "elliptic_side": EllipticSide, "torus_side": TorusSide,
    "box": Box, "cylinder": Cylinder, "elliptic_cylinder": EllipticCylinder, "frustum": Frustum,
    "convex_polyhedron": ConvexPolyhedron, "extrude": Extrude, "revolve": Revolve, "sweep": Sweep,
    "exact_solid": ExactSolid, "moved": Moved, "boolean": Boolean,
    "particle_release": ParticleRelease, "gas": Gas, "species": Species,
    "cross_section": CrossSection, "collision_channel": Channel, "frequency_sweep": FrequencySweep,
    "contents": Contents, "resource": Resource, "adjustment": Adjustment,
}
NAMES = {cls: tag for tag, cls in TYPES.items()}


def geometry_only(design):
    """Keep design relations and sharing. Never bring a study, a drive or an opaque attachment along."""
    memo = {}

    def project(p):
        if id(p) not in memo:
            memo[id(p)] = mechanical(p)
        return memo[id(p)]

    def mechanical(p):
        if isinstance(p, Part):
            return Part(p.bodies, mechanical=p.mechanical)
        if isinstance(p, Mount):
            return replace(p, part=project(p.part))
        if isinstance(p, Assembly):
            return Assembly(tuple(project(m) for m in p.mounts), shared=None)
        if isinstance(p, AnalyzerDesign):
            return replace(p, optics=project(p.optics), negative=None if p.negative is None else project(p.negative),
                           share_mirror_supplies=None)
        if isinstance(p, DualStripeAnalyzer):
            return replace(p, mirror=project(p.mirror))
        if isinstance(p, PlanarGridlessMirror):
            return replace(p, groups=None, grounded=())
        if isinstance(p, Instrument):
            return replace(p, detector=project(p.detector), accelerator=project(p.accelerator))
        if isinstance(p, Accelerator):
            return replace(p, assignments=None)
        if isinstance(p, MicrochannelPlate):
            return replace(p, boundary=None, basis=None)
        if isinstance(p, (PlanarCollector, FaradayCup)):
            return replace(p, grounded=None)
        if isinstance(p, Multipole):
            return replace(p, connections=None)
        if isinstance(p, RoundLens):
            return replace(p, rings=tuple(replace(r, group=None) for r in p.rings))
        if isinstance(p, TransverseGun):
            return replace(p, emitter=project(p.emitter))
        if isinstance(p, (HelicalFilament, StraightFilament, PlanarCathode)):
            return replace(p, material=None)
        if isinstance(p, PrimaryStudy):
            return project(p.geometry)
        if isinstance(p, (OperatingPoint, GunSetup)):
            return project(p.design)
        if isinstance(p, (ParallelPlates, ElectricSector, RightAnglePrism, Anode, WehneltOptics, CrossedCell,
                          AperturedTube, GriddedMirror, Rectilinear, MagneticSector, StripeCorrector,
                          FlightTube, Body, Plate, StripeProfile, NormalizedProfile, Path, Centerline)):
            return p
        raise TypeError("Select an editable physical design for a geometry delivery")

    return project(design)
