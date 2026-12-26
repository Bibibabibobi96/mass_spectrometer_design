"""Editable comparison problems. The small ray sets exercise mechanisms, not calibrated efficiencies."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ..assemblies.assembly import Assembly, Mount
from ..assemblies.designs.coaxial_oa_tof.coaxial import coaxial_example
from ..assemblies.designs.electron_ionization_source.design import electron_ionization_source, upstream_gun
from ..assemblies.designs.wehnelt_gun.design import example_gun
from ..components.collector.collector import PlanarCollector
from ..components.electrostatic_deflector.sector import ElectricSector
from ..components.electrostatic_lens.electrodes import Ring, RoundLens
from ..components.ion_processor.electrodes import Extraction
from ..components.ion_processor.geometry import two_pressure_design
from ..components.ionization_cell import CrossedCell
from ..components.magnetic_deflector.sector import MagneticSector
from ..components.multipole import AlongPath, Multipole, Round, Segment, Taper, round_rods
from ..fields.drive import RFDrive, StaticDrive
from ..geometry.sector import SectorWindow
from ..geometry.solids import Cylinder
from ..model_io import open_model
from ..physics.kinematics import speed_m_s
from ..physics.species import ion
from .conditions import GasSettings, Plane, Replay, Source, Study, axial_example
from .examples import plates, rf_lens


def _rays(positions_m, velocities, *, ids=None, mass_u=100., cohort=""):
    ids = range(1, len(positions_m)+1) if ids is None else ids
    rows = tuple((i, 1., 0., *p, *v) for i, p, v in zip(ids, positions_m, velocities, strict=True))
    return Source(shape="table", count=len(rows), mass_u=mass_u, rows=rows, weight_kind="relative", cohort=cohort)


def _native(source, plane, bounds, points, duration, *, pitch=.0000625, step=2e-9, **conditions):
    return Study(backend="simion", electric="electrodes", source=source, plane=plane, bounds_m=bounds,
                 points_m=tuple(map(tuple, points)), duration_s=duration, pitch_m=pitch, surface="fractional",
                 deflection_m=1.e-6, max_step_s=step, field_step_s=25e-9, **conditions)


def _sector(kind):
    """C1-E. The magnet case uses its prescribed uniform vacuum field without a model of the poles."""
    beam = ion(100., 1)
    energy = 20.*beam.charge_c
    speed = speed_m_s(beam, energy)
    window = SectorWindow(.00325, .00475, .003, np.pi/2)
    rays = ((0., 20.), (.02, 20.), (-.02, 20.), (0., 19.5), (0., 20.5), (0., 20.), (0., 20.))
    source = _rays([[0., -z, 0.] for z in (0.,)*5 + (.0002, -.0002)],
                   [(u*speed, 0., speed*np.sqrt(e/20.-u*u)) for u, e in rays], ids=range(7, 50, 7))
    plane = Plane("Exit", (0., 0., 0.), radius_m=.00075)
    key = "part" if kind == "magnet" else "arc"
    links = dict(source=(key, 0.), plane=(key, 1.), stations=(key, tuple(np.linspace(0., 1., 13))))
    if kind == "magnet":
        sector = MagneticSector(window)
        bz = sector.magnetic_t(beam, radius_m=.004, kinetic_j=energy)
        study = Study(source=source, plane=plane, duration_s=1.32e-6, max_step_s=1.e-8, points_m=(), bindings=links,
                      magnet=({"kind": "uniform", "magnetic_t": (0., 0., bz)},))
        return sector, None, study
    part = ElectricSector(window, .0005, kind)
    design = Assembly((Mount("arc", part),))
    potentials = part.voltages_v(beam, radius_m=.004, kinetic_j=energy, orbit_v=0.)
    table = design.wiring().bind({("arc", name): StaticDrive(v) for name, v in potentials.items()})
    return design, table, _native(source, plane, ((-.006, -.006, -.0035), (.006, .006, .0035)), (), 1.24e-6, bindings=links)


def _lens():
    """C1-E independent three-ring lens. The downstream plane is inside the computation box."""
    lens = RoundLens(tuple(Ring.tube(key, key, bore_m=.00075, outer_m=.002, start_m=z, stop_m=z+.0005)
                           for key, z in zip(("first", "middle", "last"), (.0005, .0015, .0025))))
    design = Assembly((Mount("lens", lens),))
    wiring = design.wiring()
    drives = wiring.bind({k: StaticDrive(-30. if k[1] == "middle" else 0.) for k in wiring.inputs})
    rays = [(x, 0., 20.) for x in (0., .05, -.05, .25, -.25, .5, .7)]
    rays += [(.2, .03, 20.), (.2, -.03, 20.), (.25, 0., 19.), (.25, 0., 21.), (.79, 0., 20.), (1.2, 0., 20.)]
    beam = ion(100., 1)
    v = speed_m_s(beam, 20.*beam.charge_c)
    source = _rays([(x*.001, 0., -.0015) for x, _, _ in rays],
                   [np.array([u, 0., 1.])*v*np.sqrt(e/20./(1+u*u)) for _, u, e in rays], ids=range(7, 92, 7))
    points = [(x, 0., z*.001) for x in (0., .00025, .0006) for z in np.arange(-1.5, 5.51, .125)]
    return design, drives, _native(source, Plane("Exit", (0., 0., .0055), radius_m=.0025),
                                   ((-.0025, -.0025, -.002), (.0025, .0025, .006)), points, 1.5e-6)


def _guide(kind):
    """C1-G. Each exit aperture is a passive diagnostic, not a hard material edge."""
    offsets = np.array([[0., 0.], [.15, .06], [.4, .15], [.65, .3], [-.18, .4], [.5, -.5]])*.001
    if kind == "cone":
        guide = replace(round_rods(4, .004, .001, -.025, .025), route=Taper(.002, .0005))
        positions = np.c_[5.*offsets, np.full(6, -.001)]
        velocities = [(0., 0., 9000.)]*6
        pitch, duration, drive = .00025, 6.4e-6, RFDrive(82., 1.1e6, waveform="cosine")
        bounds = ((-.008, -.008, -.03), (.008, .008, .033))
        fractions = (.1, .7, .9)
    else:
        quarter = kind == "bend"
        arc = AlongPath.circular(.006, np.pi/2 if quarter else np.pi)
        guide = Multipole(3 if quarter else 4, .001, Round(.00055 if quarter else .00036),
                          (Segment("", 0., arc.line.length_m),), route=arc)
        positions = np.c_[offsets[:, 0], -offsets[:, 1], np.full(6, -.00075)]
        velocities = [(0., 0., 1500.)]*6
        pitch, duration, drive = .000125, 8e-6 if quarter else 14e-6, RFDrive(23., 2.e6, waveform="cosine")
        bounds = ((-.01, -.003, -.004), (.01, .01, .004))
        edge = .0001/arc.line.length_m
        fractions = tuple(np.linspace(edge, 1.-edge, 9))
    plane = Plane("Exit", (0., 0., 0.), radius_m=None)
    links = dict(source=("A", "entrance"), plane=("A", "exit"), stations=("A", fractions))
    design = Assembly((Mount("A", guide),))
    table = design.wiring().bind({("A", "rf"): drive, ("A", "dc"): StaticDrive(0.)})
    source = _rays(positions, velocities, ids=(17, 29, 53, 71, 81, 97))
    return design, table, _native(source, plane, bounds, (), duration, pitch=pitch, bindings=links)


def _transfer(*, capture=False):
    """Transfer or quench in a short standalone IP, with no upstream multipole."""
    ip = replace(two_pressure_design(), high_m=.010, low_m=.014)
    design = Assembly((Mount("ip", ip),))
    timing = Extraction(rf=RFDrive(500., 3.7e6, waveform="cosine"), delay_cycles=.5,
                        capture_end_s=0., transfer_end_s=.4e-6, lift_end_s=1.e-6, capture_hp_offset_v=-5.,
                        capture_lp_offset_v=0., hp_aux_capture_relative_v=3.,
                        hp_transfer_offset_v=5., hp_aux_transfer_relative_v=20., lp_outer_relative_v=5.,
                        lp_inner_relative_v=-1., entrance_lens_v=0., end_lens_relative_v=50.,
                        extraction_push_relative_v=900., extraction_pull_relative_v=-900.,
                        extraction_shield_relative_v=-900., lift_v=4000. if capture else 0.)
    table, _ = timing.resolve("ip", quench_s=None)
    gas = GasSettings(kind="step", axis="z", knots_m=(0.,), pressures_pa=(1., .2),
                      velocities_m_s=((0., 0., 0.),)*2, cross_section_m2=2.27e-18, seed=524, sample_group="h")
    bounds = ((-.0005,)*3, (.0015, .0025, .0005))
    split, trap = ("ip", "pressure_split"), ("ip", "trap")
    links = dict(bounds="geometry", gas=split)
    if capture:
        links.update(source=trap, probes=trap, capture=trap, plane=("ip", "extraction"))
        center = (0., 0., 0.)
        rng = np.random.default_rng(540)
        axes = ip.frames["trap"]
        positions = rng.normal(size=(12, 3)) * [.00036, .00008, .00008]
        source = _rays(axes.local_vector(positions), axes.local_vector(rng.normal(size=(12, 3))*69.), mass_u=524.)
        control = dict(instance="ip", center_m=center, half_widths_m=(.0004, .0003, .0003),
                       times_s=tuple(np.linspace(1.05e-6, 1.25e-6, 9)), max_gap_s=1.1e-9,
                       delay_cycles=timing.delay_cycles, push_v=timing.extraction_push_relative_v,
                       pull_v=timing.extraction_pull_relative_v, shield_v=timing.extraction_shield_relative_v)
        face = Plane("Extraction", (0., 0., .0005), radius_m=.004)
        return design, table, _native(source, face, bounds, [center], 1.55e-6, pitch=.0001, step=1.e-9,
                                       bindings=links, gas=gas, action="replay", replay=Replay(capture=control))
    offsets = ((0., 0.), (.00015, .00012), (-.0001, .00025), (.00022, -.00022))
    links.update(source=split, probes=split, plane=split)
    positions = [(y, z, x) for x in (-.0015, .0015) for y, z in offsets]
    forward = np.tile((0., 0., 2000.), (4, 1))
    source = _rays(positions, np.vstack((forward, -forward)), mass_u=524.)
    face = Plane("Transfer", (0., 0., 0.), radius_m=None)
    return design, table, _native(source, face, bounds, [face.center_m], 1.5e-6, pitch=.0001, step=1.e-9, gas=gas, bindings=links)


def _reflection():
    """The same total mirror length and voltage as the example, split into two explicit stages."""
    point = coaxial_example()
    mirror = replace(point.design.mirror, stages_m=(.05, .05), ring_counts=(1, 1))
    design = replace(point.design, mirror=mirror)
    oa = {k: d for (owner, k), d in point.drives.channels.items() if owner == "oa"}
    # Put the intermediate grid below the axial energy per charge so the rays reach both stages.
    drives = design.bind(oa, mirror.static_drives((0., 70., 200.))).drives
    source = _rays([(0., 0., z) for z in (.0018, .002, .0022)], [(320., 0., 0.)]*3)
    plane = Plane("incident", (0., 0., 0.), radius_m=None, direction=-1)
    return design, drives, Study(electric="coaxial", source=source, plane=plane,
                                 bindings=dict(plane=("detector", "incident")),
                                 duration_s=40e-6, max_step_s=.5e-6, samples=241, time_s=3e-6,
                                 points_m=((0., 0., .002), (0., 0., .05), (0., 0., .15)))


def _ei(*, gun):
    """C1-I. Either the installed gun and cell electrostatics or extraction from prescribed ion births."""
    cell = CrossedCell.square(.003, .006, .0005, .001)
    plate = PlanarCollector(Cylinder(.002, .0005), grounded=False)
    supplies = ()
    if gun:
        emitter = example_gun().design
        supplies = (upstream_gun(emitter, "optics/anode_exit", gap_m=.001),)
    design = electron_ionization_source(cell, supplies=supplies, collector=plate, collector_gap_m=.001)
    bias = dict(repeller=2., extractor=-5., collector=3., filament=-70., wehnelt=-70.5, anode=0.)
    wiring = design.wiring()
    table = wiring.bind({key: StaticDrive(bias[key[1]]) for key in wiring.inputs})
    if gun:
        study = Study(backend="comsol", electric="electrodes", action="field", sample_atol_m=1.e-7,
                      bounds_m=((-.001, -.001, -.0015), (.001, .001, .0015)), mesh_level=4,
                      bindings=dict(probes=("gun", ""), bounds="geometry"),
                      points_m=tuple((0., 0., z) for z in np.linspace(.00135, .015, 25)))
    else:
        positions = np.c_[np.zeros(12), np.linspace(-.0006, .0006, 12), np.linspace(-.0007, .0007, 12)]
        source = _rays(positions, [(30., 0., 0.)]*12, mass_u=28., cohort="controls")
        face = Plane("Extraction", (0., 0., 0.), radius_m=None)
        study = _native(source, face, ((-.0015, -.001, -.002), (.0035, .001, .0005)),
                        [(0., 0., z) for z in np.linspace(-.002, .002, 5)], 1.8e-6, pitch=.0001,
                        bindings=dict(bounds="geometry", source=("cell", "interaction"), probes=("cell", "interaction"),
                                      plane=("cell", "ion_exit")))
    return design, table, study


def _coil():
    """Thin circular current loop in vacuum. No pole material or coil interception."""
    source = Source(center_m=(0., 0., -.006), shape="disk", extent_m=(.0015, .0015, 0.))
    field = dict(kind="coil", radius_m=.004, turns=100, current_a=20.)
    return None, None, Study(magnet=(field,), source=source, duration_s=3.e-6, max_step_s=5.e-8,
                             plane=Plane("Downstream", (0., 0., .006)),
                             bounds_m=((-.002, -.002, -.007), (.002, .002, .009)),
                             points_m=tuple((0., 0., z) for z in np.linspace(-.006, .006, 25)))


def _solenoid():
    """Axisymmetric magnetostatic lens. Only vacuum samples enter the beam field map."""
    from .magnetics import magnetic_points
    sources = (dict(kind="winding", r_m=(.004, .006), z_m=(-.001, .001), turns=100, current_a=1.),)
    points = magnetic_points(((-.002, -.002, -.007), (.002, .002, .009)), (9, 9, 33), sources=sources)
    return None, None, Study(action="magnetostatic", backend="comsol", magnet=sources, mesh_level=1,
                             bounds_m=((-0.03,)*3, (.03,)*3), points_m=tuple(map(tuple, points)))


def _collector():
    """Ideal face crossing and electronic readout, before comparison with independent measurements."""
    plate = PlanarCollector(Cylinder(.001, .0005))
    source = Source(center_m=(0., 0., .002), direction=(0., 0., -1.), pulse_s=.2e-6, count=8)
    return plate, None, Study(source=source, plane=Plane("incident", (0., 0., 0.), radius_m=None, direction=-1),
                              bindings=dict(plane=("part", "incident")),
                              analysis={"mode": "counts"})


CASES = {
    "R01 Axial plate gap and replay": axial_example,
    "R01 Shared trim plates": plates,
    "R01 Cylindrical sector": partial(_sector, "cylinder"),
    "R01 Spherical sector": partial(_sector, "sphere"),
    "R02 Three-ring electrostatic lens": _lens,
    "R03 RF quadrupole and lens": rf_lens,
    "R04 Tapered octupole": partial(_guide, "cone"),
    "R04 Quarter-turn hexapole": partial(_guide, "bend"),
    "R04 U-shaped octupole": partial(_guide, "uturn"),
    "R05 Two-pressure processor transfer": _transfer,
    "R05 Two-pressure capture and quench": partial(_transfer, capture=True),
    "R06 Axial OA and two-stage reflection": _reflection,
    "R07 Gun and EI cell electrostatics": partial(_ei, gun=True),
    "R07 EI extraction from supplied ions": partial(_ei, gun=False),
    "R08 Uniform magnetic deflection": partial(_sector, "magnet"),
    "R08 COMSOL winding and vacuum map": _solenoid,
    "R08 Current-loop magnetic lens": _coil,
    "R12 Collector and pulse readout": _collector,
}


def _tilted(assembly, angle_rad):
    """Rotate each complete mirror about parent X at its own mount so the gap closes along +Y.

    The angle magnitude follows C1-J. This editable alignment study retains the small design's
    center gap, both stripe pairs and supplies. The historical single-stripe trial was different.
    """
    from scipy.spatial.transform import Rotation

    def turn(mount):
        if mount.name not in ("positive", "negative"):
            return mount
        angle = -angle_rad if mount.name == "positive" else angle_rad
        pose = mount.placement
        rotation = Rotation.from_euler("x", angle).as_matrix() @ pose.rotation
        return replace(mount, placement=replace(pose, rotation=rotation))

    return replace(assembly, mounts=tuple(map(turn, assembly.mounts)))


def _lp_drift():
    """In the full installation, follow three cold LP probes through the existing 2 碌s extraction pulse.

    The passive disk at the start of the MR drift region tests the IP handoff only. No upstream
    transport, gas cooling, deflection into a mirror orbit or downstream detector is assumed.
    """
    trap, slit, drift = ("IP", "trap"), ("IP", "extraction"), ("MR", "drift")
    source = _rays([(dx, 0., 0.) for dx in (0., -.00015, .00015)], [(0., 0., 0.)]*3, mass_u=524.)
    plane = Plane("MR drift entry", (0., 0., 0.), radius_m=.002)
    local = ((-.005, -.0025, -.0015), (.005, .002, .0015))
    path = ((-.003, -.001, -.003), (.003, .001, .003))
    return Study(action="trace", backend="comsol", electric="electrodes", source=source, plane=plane,
                 duration_s=25.e-6, field_step_s=25.e-9, max_step_s=2.e-9, bounds_m=((-.005,)*3, (.005,)*3),
                 points_m=(), bindings=dict(source=trap, plane=drift, line=(trap, drift, 35), bounds="geometry",
                                            refinements=((slit, trap, slit), (drift, trap, drift))),
                 accuracy=dict(overall_m=.005, refinements=((slit, local, .0002), (drift, path, .0008))))


def _installed(path, *, analyzer=False, tilt_rad=0., trace=False, coarse=False):
    data = open_model(path).items
    design, drives = data["design"], data["drives"]
    if trace:
        slit, drift = design.frame("IP", "extraction"), design.frame("MR", "drift")
        offset = slit.local_position(drift.translation_m)
        if (not np.allclose(slit.rotation[:, 2], drift.rotation[:, 2], rtol=0., atol=1.e-12)
                or not np.allclose(offset[:2], 0., atol=1.e-12) or offset[2] <= 0):
            raise ValueError("Start this comparison with aligned extraction and MR drift datums")
        motion = _lp_drift()
        if coarse:
            motion = replace(motion, accuracy={}, mesh_level=9,
                             bindings={k:v for k,v in motion.bindings.items() if k != "refinements"})
        return design, drives, motion
    if not analyzer:
        return design, drives, Study(action="voltages", duration_s=3.e-6, samples=151)
    part = design.extract("MR")
    supplies = {(key.removeprefix("MR/"), name): drive for (key, name), drive in drives.for_instance("MR").channels.items()}
    installed = _tilted(part.assembly, tilt_rad) if tilt_rad else part.assembly
    table = installed.wiring().bind(supplies)
    bounds = ((-.005,)*3, (.005,)*3)
    center = part.optics.center_y_m
    span = part.optics.drift_length_m/4
    lines = (center-span, center, center+span) if tilt_rad else (center,)
    study = Study(action="field", backend="comsol", electric="electrodes", bounds_m=bounds, bindings=dict(bounds="geometry"),
                  points_m=tuple((0., y, t*part.optics.entrance_z_m) for y in lines for t in np.linspace(-1., 1., 31)))
    return installed if tilt_rad else part, table, study


def external_cases(folder):
    """Open each shipped design only when selected. Missing files are reported by the model reader."""
    rf = Path(folder)/"RF-IP-MR.msd.json"
    return {"R09 Stripe MR analyzer electrostatics": partial(_installed, rf, analyzer=True),
            "R09 Tilted mirrors with dual stripes": partial(_installed, rf, analyzer=True, tilt_rad=.272893e-3),
            "R10 RF-IP-MR installed voltages": partial(_installed, rf),
            "R10 Dynamic LP to MR - coarse check": partial(_installed, rf, trace=True, coarse=True),
            "R10 Installed vacuum LP to MR drift": partial(_installed, rf, trace=True),
            "R11 Full-Instrument installed voltages": partial(_installed, Path(folder)/"Full-Instrument.msd.json")}
