"""Closed document vocabulary with static imports only on selected paths."""

from functools import cache


# Keys in the file are scientific names. Implementation locations never come from a document.
TYPES = {
    "assemblies.assembly": {"alignment": "Alignment", "assembly": "Assembly", "mount": "Mount"},
    "assemblies.designs.coaxial_oa_tof.housing": {"flight_tube": "FlightTube"},
    "assemblies.designs.coaxial_oa_tof.instrument": {"coaxial_oa_tof": "Instrument",
        "coaxial_operating_point": "OperatingPoint"},
    "assemblies.designs.dual_stripe_mr_tof.geometry": {"dual_stripe_analyzer": "DualStripeAnalyzer",
        "dual_stripe_mr_tof": "AnalyzerDesign", "stripe_cut": "StripeCut"},
    "assemblies.designs.shielded_multipole.design": {"shielded_multipole": "ShieldedMultipole"},
    "assemblies.designs.wehnelt_gun.design": {"gun_bias": "GunBias", "gun_domain": "GunDomain",
        "gun_setup": "GunSetup", "transverse_gun": "TransverseGun"},
    "assemblies.measurements": {"measurement_location": "Location", "reference_leg": "Leg"},
    "components.collector.collector": {"cylindrical_cup": "CylindricalCup", "faraday_cup": "FaradayCup", "planar_collector": "PlanarCollector"},
    "components.electron_emitter.emission": {"emission": "Emission"},
    "components.electron_emitter.geometry": {"helical_filament": "HelicalFilament",
        "straight_filament": "StraightFilament", "planar_cathode": "PlanarCathode"},
    "components.electrostatic_deflector.plates": {"plate_change": "PlateChange", "parallel_plates": "ParallelPlates"},
    "components.electrostatic_deflector.sector": {"sector_change": "SectorChange", "centered_window": "CenteredWindow", "electric_sector": "ElectricSector"},
    "components.electrostatic_lens.electrodes": {"ring": "Ring", "lens_tube": "Tube", "round_lens": "RoundLens"},
    "components.electrostatic_prism.wedge": {"right_angle_prism": "RightAnglePrism"},
    "components.gun_optics.geometry": {"anode": "Anode", "wehnelt_optics": "WehneltOptics"},
    "components.ion_mirror.gridded.mirror": {"gridded_mirror": "GriddedMirror"},
    "components.ion_mirror.planar_gridless.mirror": {"mirror_plate": "Plate",
        "planar_gridless_mirror": "PlanarGridlessMirror"},
    "components.ion_processor.electrodes": {"processor_extraction": "Extraction"},
    "components.ion_processor.geometry": {"rectilinear_processor": "Rectilinear",
        "processor_electrode_change": "ElectrodeChange"},
    "components.ionization_cell.crossed": {"crossed_cell": "CrossedCell"},
    "components.ionization_cell.geometry": {"apertured_tube": "AperturedTube"},
    "components.ionization_cell.ionization": {"volume_source": "VolumeSource",
        "constant_loss": "ConstantLoss", "primary_study": "PrimaryStudy"},
    "components.magnetic_deflector.sector": {"magnetic_sector": "MagneticSector"},
    "components.microchannel_plate.plate": {"microchannel_plate": "MicrochannelPlate", "pores": "Channels"},
    "components.multipole.electrodes": {"rod_change": "RodChange", "multipole": "Multipole"},
    "components.multipole.layout": {"segment_stack": "SegmentStack", "rod_segment": "Segment"},
    "components.multipole.path": {"circular_bend": "CircularBend", "along_path": "AlongPath"},
    "components.multipole.profiles": {"rod_contour": "Contour", "round_rod": "Round", "elliptic_rod": "Ellipse",
        "equipotential": "Equipotential"},
    "components.multipole.taper": {"taper": "Taper"},
    "components.orthogonal_accelerator.acceleration": {
        "axial_accelerator": "AxialAccelerator", "shielded_accelerator": "ShieldedAccelerator"},
    "components.part.part": {"part": "Part"},
    "components.stripe_corrector.corrector": {"stripe_corrector": "StripeCorrector"},
    "components.stripe_corrector.profile": {"stripe_profile": "StripeProfile",
        "normalized_profile": "NormalizedProfile"},
    "fields.accuracy": {"resolution": "Resolution", "refinement": "Refinement",
        "field_accuracy": "FieldAccuracy"},
    "fields.drive": {"static_drive": "StaticDrive", "pulse_drive": "PulseDrive", "ramp": "Ramp",
        "sampled_drive": "SampledDrive", "rf_drive": "RFDrive", "sum_drive": "SumDrive",
        "segments": "Segments", "frequency_sweep": "Sweep"},
    "fields.timing": {"timing": "Timing", "trigger": "Trigger", "control_action": "Action",
        "control": "Control"},
    "fields.weighting": {"weighting": "Weighting"},
    "fields.wiring": {"connection": "Connection", "phase_lock": "PhaseLock", "wiring": "Wiring",
        "drive_table": "DriveTable", "partial_drives": "PartialDrives"},
    "geometry.centerline": {"centerline": "Centerline"},
    "geometry.curves": {"bspline_curve": "BSplineCurve", "line": "Line", "arc": "Arc", "helix": "Helix",
        "polynomial": "Polynomial", "curve_path": "Path"},
    "geometry.electrodes": {"axial_potential": "AxialPotential", "body": "Body", "electrode": "Electrode",
        "ideal_grid": "IdealGrid"},
    "geometry.extent": {"extent": "Extent"},
    "geometry.measurement": {"measurement_section": "Section"},
    "geometry.placement": {"placement": "Placement"},
    "geometry.sector": {"sector_window": "SectorWindow"},
    "geometry.shapes": {"observation_plane": "ObservationPlane", "round_side": "RoundSide",
        "radial_surface": "RadialSurface", "elliptic_side": "EllipticSide", "torus_side": "TorusSide"},
    "geometry.solids": {"box": "Box", "cylinder": "Cylinder", "elliptic_cylinder": "EllipticCylinder",
        "frustum": "Frustum", "convex_polyhedron": "ConvexPolyhedron", "extrude": "Extrude",
        "revolve": "Revolve", "sweep": "Sweep", "exact_solid": "ExactSolid", "moved": "Moved",
        "boolean": "Boolean"},
    "geometry.stack": {"affine_length": "AffineLength"},
    "measurement.acquisition": {"readout_group": "ReadoutGroup", "discriminator": "Discriminator",
        "timer": "Timer", "digitizer": "Digitizer"},
    "measurement.response": {"response_scope": "ResponseScope", "response_table": "ResponseTable",
        "joint_response": "JointResponse", "response_output": "Output"},
    "measurement.signals": {"impulse": "Impulse"},
    "model_io.definitions": {"contents": "Contents", "resource": "Resource", "adjustment": "Adjustment"},
    "particles.release": {"particle_release": "ParticleRelease"},
    "physics.collisions.rates": {"cross_section": "CrossSection", "collision_channel": "Channel"},
    "physics.gas": {"gas": "Gas"},
    "physics.species": {"species": "Species"},
    "physics.time": {"sample_clock": "SampleClock"},
}
_BY_TAG = {tag: (domain, name) for domain, entries in TYPES.items() for tag, name in entries.items()}
_BY_TYPE = {("msdesign." + domain, name): tag for tag, (domain, name) in _BY_TAG.items()}


@cache
def model_type(tag):
    if tag not in _BY_TAG:
        raise ValueError(f"Unknown model type {tag}")
    domain, name = _BY_TAG[tag]
    match domain:
        case "assemblies.assembly": from ..assemblies import assembly as source
        case "assemblies.designs.coaxial_oa_tof.housing": from ..assemblies.designs.coaxial_oa_tof import housing as source
        case "assemblies.designs.coaxial_oa_tof.instrument": from ..assemblies.designs.coaxial_oa_tof import instrument as source
        case "assemblies.designs.dual_stripe_mr_tof.geometry": from ..assemblies.designs.dual_stripe_mr_tof import geometry as source
        case "assemblies.designs.shielded_multipole.design": from ..assemblies.designs.shielded_multipole import design as source
        case "assemblies.designs.wehnelt_gun.design": from ..assemblies.designs.wehnelt_gun import design as source
        case "assemblies.measurements": from ..assemblies import measurements as source
        case "components.collector.collector": from ..components.collector import collector as source
        case "components.electron_emitter.emission": from ..components.electron_emitter import emission as source
        case "components.electron_emitter.geometry": from ..components.electron_emitter import geometry as source
        case "components.electrostatic_deflector.plates": from ..components.electrostatic_deflector import plates as source
        case "components.electrostatic_deflector.sector": from ..components.electrostatic_deflector import sector as source
        case "components.electrostatic_lens.electrodes": from ..components.electrostatic_lens import electrodes as source
        case "components.electrostatic_prism.wedge": from ..components.electrostatic_prism import wedge as source
        case "components.gun_optics.geometry": from ..components.gun_optics import geometry as source
        case "components.ion_mirror.gridded.mirror": from ..components.ion_mirror.gridded import mirror as source
        case "components.ion_mirror.planar_gridless.mirror": from ..components.ion_mirror.planar_gridless import mirror as source
        case "components.ion_processor.electrodes": from ..components.ion_processor import electrodes as source
        case "components.ion_processor.geometry": from ..components.ion_processor import geometry as source
        case "components.ionization_cell.crossed": from ..components.ionization_cell import crossed as source
        case "components.ionization_cell.geometry": from ..components.ionization_cell import geometry as source
        case "components.ionization_cell.ionization": from ..components.ionization_cell import ionization as source
        case "components.magnetic_deflector.sector": from ..components.magnetic_deflector import sector as source
        case "components.microchannel_plate.plate": from ..components.microchannel_plate import plate as source
        case "components.multipole.electrodes": from ..components.multipole import electrodes as source
        case "components.multipole.layout": from ..components.multipole import layout as source
        case "components.multipole.path": from ..components.multipole import path as source
        case "components.multipole.profiles": from ..components.multipole import profiles as source
        case "components.multipole.taper": from ..components.multipole import taper as source
        case "components.orthogonal_accelerator.acceleration": from ..components.orthogonal_accelerator import acceleration as source
        case "components.part.part": from ..components.part import part as source
        case "components.stripe_corrector.corrector": from ..components.stripe_corrector import corrector as source
        case "components.stripe_corrector.profile": from ..components.stripe_corrector import profile as source
        case "fields.accuracy": from ..fields import accuracy as source
        case "fields.drive": from ..fields import drive as source
        case "fields.timing": from ..fields import timing as source
        case "fields.weighting": from ..fields import weighting as source
        case "fields.wiring": from ..fields import wiring as source
        case "geometry.centerline": from ..geometry import centerline as source
        case "geometry.curves": from ..geometry import curves as source
        case "geometry.electrodes": from ..geometry import electrodes as source
        case "geometry.extent": from ..geometry import extent as source
        case "geometry.measurement": from ..geometry import measurement as source
        case "geometry.placement": from ..geometry import placement as source
        case "geometry.sector": from ..geometry import sector as source
        case "geometry.shapes": from ..geometry import shapes as source
        case "geometry.solids": from ..geometry import solids as source
        case "geometry.stack": from ..geometry import stack as source
        case "measurement.acquisition": from ..measurement import acquisition as source
        case "measurement.response": from ..measurement import response as source
        case "measurement.signals": from ..measurement import signals as source
        case "model_io.definitions": from ..model_io import definitions as source
        case "particles.release": from ..particles import release as source
        case "physics.collisions.rates": from ..physics.collisions import rates as source
        case "physics.gas": from ..physics import gas as source
        case "physics.species": from ..physics import species as source
        case "physics.time": from ..physics import time as source
        case _: raise ValueError("Missing internal model binding")
    return getattr(source, name)


@cache
def type_name(cls):
    tag = _BY_TYPE.get((cls.__module__, cls.__name__))
    if tag is not None and model_type(tag) is not cls:
        raise ValueError("Unexpected design type")
    return tag
