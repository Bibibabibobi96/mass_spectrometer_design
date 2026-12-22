"""Editable starting dimensions, never calibrated working points."""
from math import pi

from msdesign.assemblies.assembly import Assembly, Mount, Alignment, datums
from msdesign.assemblies.designs.coaxial_oa_tof.coaxial import coaxial_design, coaxial_example
from msdesign.assemblies.designs.dual_stripe_mr_tof.geometry import AnalyzerDesign, DualStripeAnalyzer, StripeCut
from msdesign.assemblies.designs.wehnelt_gun.design import example_gun
from msdesign.components.collector.collector import PlanarCollector
from msdesign.components.electrostatic_deflector.plates import ParallelPlates
from msdesign.components.electrostatic_deflector.sector import ElectricSector
from msdesign.components.electrostatic_lens.electrodes import RoundLens, Ring
from msdesign.components.electrostatic_prism.wedge import RightAnglePrism
from msdesign.components.electron_emitter.geometry import HelicalFilament, StraightFilament
from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror, Plate
from msdesign.components.ion_processor.geometry import two_pressure_design
from msdesign.components.ionization_cell.crossed import CrossedCell
from msdesign.components.magnetic_deflector.sector import MagneticSector
from msdesign.components.multipole import Multipole, Round, Segment, Taper, AlongPath, round_rods
from msdesign.components.part.part import Part
from msdesign.components.stripe_corrector.profile import StripeProfile
from msdesign.fields.drive import StaticDrive, RFDrive
from msdesign.geometry.curves import Path, Line, Arc, BSplineCurve
from msdesign.geometry.electrodes import Body
from msdesign.geometry.placement import Placement, align
from msdesign.geometry.sector import SectorWindow
from msdesign.geometry.solids import (
    Box, Cylinder, EllipticCylinder, Frustum, Boolean, ConvexPolyhedron, Extrude, Revolve, Sweep,
)
from msdesign.geometry.stack import AffineLength
from .document import Document


def analyzer():
    def edge(z):
        return BSplineCurve(degree=2, knots=(0., 0., 0., 1., 1., 1.),
                            control_points_m=((0., z), (.04, z+.003), (.08, z+.001)))

    def stripe(z):
        return StripeProfile(edge(z), edge(z+.008))

    plate = Plate(.05, .1, .003, (.03, .09))
    mirror = PlanarGridlessMirror((("guard", plate), ("a", plate), ("b", plate),
                                   ("back", Plate(.05, .1, .003))), (.004,)*3,
                                  tuple((s, s) for s in ("guard", "a", "b", "back")), ("guard",))
    optics = DualStripeAnalyzer(mirror, .05, .04, stripe(.028), stripe(.01), .08)
    return AnalyzerDesign(optics, StripeCut(AffineLength(), .024, None),
                          StripeCut(AffineLength(), .024, None), True, .004)


def guide(angle):
    path = AlongPath.circular(.024, angle)
    return Multipole(3, .003, Round(.001), (Segment("", 0., path.line.length_m),), route=path)


def rods():
    return round_rods(2, .003, .0015, 0., .028)


def lens():
    return RoundLens(tuple(Ring.tube(f"ring{i}", f"bias{i}", bore_m=.003, outer_m=.008,
                                     start_m=z, stop_m=z+.004) for i, z in enumerate((0., .006, .012))))


def mounted(z, name, part):
    return Mount(name, part, Placement(translation_m=(0., 0., z)))


def tandem():
    q = rods()
    pair = Assembly((Mount("front", q), Mount("rear", q, Alignment("front", "exit", "entrance", .006))),
                    shared=((("rear", "rf"), ("front", "rf")),))
    return Document(pair, {("front", "rf"): RFDrive(100., 1e6), ("front", "dc"): StaticDrive(5.),
                           ("rear", "dc"): StaticDrive(-3.)})


def split():
    def metal(key, x):
        return Body(key, Box(.003, .008, .001), Placement(translation_m=(x, 0., 0.)))
    rear = Part((metal("left", -.0025), metal("right", .0025)), group="bias", gains=(("trim", 1.),))
    front = Part((Body("plate", Box(.008, .008, .001)),), group="bias", gains=(("bias", 1.), ("aux", -1.)))
    stage = Assembly((mounted(-.004, "rear", rear), mounted(.003, "front", front)),
                     shared=((("front", "aux"), ("rear", "trim")),))
    return Document(Assembly((Mount("stage", stage),)), {("stage/rear", "trim"): StaticDrive(12.),
                                                       ("stage/front", "bias"): StaticDrive(3.)})


def reflectron():
    point = coaxial_example()
    return Document(point.design, point.drives.channels)


def crossed_source():
    setup = example_gun()
    gun = setup.design
    cell = CrossedCell(.005, .01, .001, .002)
    opposite = Placement(((-1, 0, 0), (0, 1, 0), (0, 0, -1)), cell.frames["exit"].translation_m)
    right = align(datums(gun)["optics/anode_exit"], opposite, gap_m=-.006)
    pair = Assembly((Mount("cell", cell),
                     Mount("left", gun, Alignment("cell", "entrance", "optics/anode_exit", -.006)),
                     Mount("right", gun, right),
                     Mount("lens", lens(), Alignment("cell", "extraction", "entrance", .006))),
                    platform=("cell", "platform"))
    channels = setup.bias.channels("left") | setup.bias.channels("right")
    channels.update({("cell", "platform"): StaticDrive(0.), ("cell", "repeller"): StaticDrive(75.),
                     ("cell", "extractor"): StaticDrive(40.)})
    channels.update({("lens", f"bias{i}"): StaticDrive(v) for i, v in enumerate((40., 20., 0.))})
    return Document(pair, channels)


def shape_example(name):
    box, hole = Box(.016, .012, .002), Cylinder(.003, .002)
    tri = ((0., 0.), (.01, 0.), (.005, .006))
    profile = Path(tuple(Line(a, b) for a, b in zip(tri, tri[1:]+tri[:1])))
    ring = Path(tuple(Arc((.006, .002), .0015, start, pi) for start in (0., pi)))
    shapes = {"Box": box, "Cylinder": hole, "Cone": Frustum(.003, .005, .01),
              "Ellipse": EllipticCylinder(.005, .003, .008),
              "Polyhedron": ConvexPolyhedron(((0.,0.,0.),(.01,0.,0.),(0.,.01,0.),(0.,0.,.01))),
              "Extrude": Extrude(profile, .005), "Revolve": Revolve(ring),
              "Sweep": Sweep(Path((Line((0., 0., 0.), (.01, 0., .005)),)), .001),
              "Slotted plate": Boolean("difference", box, (Box(.003, .008, .002),)),
              "Bored plate": Boolean("difference", box, (hole,))}
    return Part((Body("body", shapes[name]),), group="bias")


SHAPES = ("Box", "Cylinder", "Cone", "Ellipse", "Polyhedron", "Extrude", "Revolve", "Sweep",
          "Bored plate", "Slotted plate")
COMPONENTS = {
    "Quadrupole": rods, "Tapered octupole": lambda: Multipole(
        4, .004, Round(.001), (Segment("in", 0., .02), Segment("out", .022, .05)), route=Taper(.003)),
    "U-shaped guide": lambda: guide(pi), "Quarter bend": lambda: guide(pi/2),
    "Lens": lens, "Orthogonal accelerator": lambda: coaxial_design().accelerator,
    "Gridded mirror": lambda: coaxial_design().mirror, "Planar mirror": lambda: analyzer().optics.mirror,
    "Stripe": lambda: analyzer().assembly().extract("outer"), "Prism": lambda: RightAnglePrism(.01, .002, .003),
    "Processor": two_pressure_design, "Plates": lambda: ParallelPlates(.005, .01, .02, .001),
    "Electric sector": lambda: ElectricSector(SectorWindow(.09, .11, .03, pi/2), .001, "cylinder"),
    "Magnetic reference": lambda: MagneticSector(SectorWindow(.09, .11, .03, pi/2)),
    "Straight filament": lambda: StraightFilament(.00005, .003, None), "Coil": HelicalFilament,
    "Wehnelt gun": lambda: example_gun().design, "Ionization cell": lambda: CrossedCell(.005, .01, .001, .002),
    "Collector": lambda: PlanarCollector(Cylinder(.005, .001)), "MR analyzer": analyzer,
    "OA reflectron": coaxial_design,
}
EXAMPLES = {"Tandem quadrupoles": tandem, "Three electrodes": split, "OA reflectron": reflectron,
            "Dual stripe analyzer": lambda: Document(analyzer()), "Opposed electron guns": crossed_source}
