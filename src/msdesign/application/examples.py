"""Installed examples for script and desktop comparisons, independent of local programs."""

import numpy as np

from ..analysis.fields.harmonics import Ring as ProbeRing
from ..assemblies.assembly import Assembly, Mount
from ..components.electrostatic_lens.electrodes import Ring, RoundLens
from ..components.multipole import round_rods
from ..components.part.part import Part
from ..fields.drive import RFDrive, StaticDrive
from ..geometry.electrodes import Body
from ..geometry.placement import Placement
from ..geometry.solids import Box, Cylinder
from .conditions import Plane, Source, Study


def rf_lens():
    """C1-F quadrupole, three rings and collector in one field."""
    guide = round_rods(2, .001, .0005, -.0025, -.0005)
    rings = tuple(Ring.tube(key, key, bore_m=.00075, outer_m=.002, start_m=z, stop_m=z+.0005)
                  for key, z in zip(("ground_in", "central", "ground_out"), (.0005, .0015, .0025)))
    face = Part((Body("face", Cylinder(.002, .0005)),), group="readout")
    design = Assembly((Mount("A", guide), Mount("lens", RoundLens(rings)),
                       Mount("collector", face, Placement(translation_m=(0., 0., .004)))))
    wiring = design.wiring()
    drives = wiring.bind(dict.fromkeys(wiring.inputs, StaticDrive(0.)) |
                         {("A", "rf"): RFDrive(1., 1.e6), ("lens", "central"): StaticDrive(-2.)})
    source = Source(shape="table", count=3, weight_kind="relative", rows=(
        (17, 1., 0., 0., 0., -.003, 0., 0., 3000.),
        (29, 3., 0., .00025, .000125, -.003, 0., 0., 3000.),
        (53, 1., 0., .000875, 0., -.003, 0., 0., 3000.)))
    probes = ProbeRing((0., 0., -.0015), .00075, 64).positions_m
    points = (*map(tuple, probes.tolist()), *((0., 0., float(z)) for z in np.linspace(-.0035, .0035, 15)))
    local = ((-.001, -.001, -.0031), (.001, .001, .0041))
    study = Study(backend="simion", electric="electrodes", source=source, points_m=points,
                  plane=Plane("Collector approach", (0., 0., -.0005), radius_m=.002),
                  bindings=dict(plane=("collector", "body_face")),
                  bounds_m=((-.003, -.003, -.004), (.003, .003, .005)), duration_s=3e-6,
                  max_step_s=2e-9, field_step_s=25e-9, pitch_m=62.5e-6, surface="fractional",
                  accuracy=dict(overall_m=.0009, refinements=((("vacuum", "center"), local, .00027),)),
                  recover_field=True)
    return design, drives, study


def plates():
    """C2-D split rear electrode and front plate sharing a reversed trim supply."""
    rear = Part(tuple(Body(name, Box(.003, .008, .001), Placement(translation_m=(x, 0., -.004)))
                      for name, x in (("left", -.0025), ("right", .0025))),
                group="bias", gains=(("trim", 1.),))
    front = Part((Body("plate", Box(.008, .008, .001), Placement(translation_m=(0., 0., .003))),),
                 group="bias", gains=(("bias", 1.), ("trim", -1.)))
    stage = Assembly((Mount("rear", rear), Mount("front", front)), shared=((("front", "trim"), ("rear", "trim")),))
    design = Assembly((Mount("stage", stage),))
    drives = design.wiring().bind({("stage/front", "bias"): StaticDrive(3.), ("stage/rear", "trim"): StaticDrive(12.)})
    rows = tuple((i, w, 0., x*1e-3, 0., 0., 0., 0., vz) for i, w, x, vz in zip(
        (9, 9007199254740993, 5, 10, 11, 57), (1., 2., 3., 2., 1., .5),
        (0., 1., -1., .1, .35, -.8), (1200., 1100., 1000., 900., 1300., 1400.), strict=True))
    source = Source(mass_u=524., shape="table", count=6, weight_kind="relative", rows=rows)
    study = Study(backend="simion", electric="electrodes", source=source,
                  plane=Plane("Passage", (0., 0., .00005), radius_m=.002),
                  points_m=((0., 0., 0.), (.001, 0., .001), (-.001, 0., .001)),
                  bounds_m=((-.006,)*3, (.006,)*3), duration_s=1e-7, max_step_s=1e-9,
                  field_step_s=1e-7, particle_times_s=(.5e-7,), pitch_m=.000125, surface="fractional",
                  mesh_level=6, recover_field=True)
    return design, drives, study
