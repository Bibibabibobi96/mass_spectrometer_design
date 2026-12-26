"""Editable inputs to the desktop study commands. Lengths and times are in SI."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Source:
    mass_u: float = 100.
    charge_e: int = 1
    count: int = 4
    weight: float = 1.
    weight_kind: Literal["count", "relative", "importance"] = "count"
    cohort: str = ""
    seed: int = 524
    center_m: tuple = (0., 0., 0.)
    extent_m: tuple = (.0001, .0001, 0.)
    shape: Literal["box", "disk", "table"] = "box"
    energy_ev: float = 10.
    spread_ev: float = 0.
    direction: tuple = (0., 0., 1.)
    half_angle_rad: float = 0.
    birth_s: float = 0.
    pulse_s: float = 0.
    rows: tuple = ()  # ID, weight, time, x, y, z, vx, vy, vz
    species_name: str = "ion"
    state_kind: Literal["birth", "secondary"] = "birth"
    weight_basis: str = ""
    origin: dict = field(default_factory=dict)
    rotation: tuple = ()


@dataclass(frozen=True)
class GasSettings:
    kind: Literal["vacuum", "uniform", "step", "linear"] = "vacuum"
    species: str = "N2"
    mass_u: float = 28.
    temperature_k: float = 300.
    pressure_pa: float = .1
    velocity_m_s: tuple = (0., 0., 0.)
    axis: Literal["x", "y", "z"] = "z"
    knots_m: tuple = ()
    pressures_pa: tuple = ()
    velocities_m_s: tuple = ()
    cross_section_m2: float = 1.e-18
    seed: int = 525
    sample_group: str = "study"


@dataclass(frozen=True)
class Plane:
    name: str = "Exit"
    center_m: tuple = (0., 0., .002)
    normal: tuple = (0., 0., 1.)
    radius_m: float | None = .001
    direction: Literal[1, -1] = 1
    inner_radius_m: float = 0.
    half_widths_m: tuple | None = None
    width_axis: tuple | None = None

    @property
    def follows_aperture(self):
        return self.radius_m is None and self.half_widths_m is None


@dataclass(frozen=True)
class Replay:
    channel: str = ""
    delay_s: float = 0.
    voltage_v: float = 0.
    capture: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Study:
    source: Source = field(default_factory=Source)
    gas: GasSettings = GasSettings()
    plane: Plane = Plane()
    replay: Replay = field(default_factory=Replay)
    magnet: tuple = ()
    analysis: dict = field(default_factory=dict)
    electric: Literal["uniform", "map", "axial", "coaxial", "electrodes"] = "uniform"
    electric_v_m: tuple = (0., 0., 0.)
    electric_map: dict = field(default_factory=dict)
    axial_groups: tuple = ()
    axial_z_m: tuple = ()
    backend: Literal["reference", "simion", "comsol"] = "reference"
    action: Literal["field", "trace", "replay", "voltages", "magnetostatic", "geometry"] = "trace"
    time_s: float = 0.
    points_m: tuple = ((0., 0., 0.),)
    duration_s: float = 1.e-6
    max_step_s: float = 2.e-8
    samples: int = 51
    bounds_m: tuple = ((-.005, -.005, -.005), (.005, .005, .005))
    pitch_m: float = .0001
    deflection_m: float = 0.
    surface: Literal["none", "fractional"] = "none"
    convergence: float = 1.e-7
    mesh_level: int = 5
    field_step_s: float = 0.
    sample_atol_m: float = 0.
    particle_times_s: tuple = ()
    recover_field: bool = False
    accuracy: dict = field(default_factory=dict)
    bindings: dict = field(default_factory=dict)

    def resolved(self, design):
        """Resolve the editable offsets once for this installation. Unbound inputs stay in lab coordinates."""
        if self.action in ("trace", "replay") and self.plane.follows_aperture and "plane" not in self.bindings:
            raise ValueError("An automatic aperture requires a bound observation site")
        if not self.bindings or self.action in ("geometry", "voltages", "magnetostatic"):
            return self
        from .coordinates import resolve
        return resolve(design, self)

    def __post_init__(self):
        if not isinstance(self.bindings, dict):
            raise ValueError("Specify study bindings by input name")
        for name, cls in (("source", Source), ("gas", GasSettings), ("plane", Plane), ("replay", Replay)):
            value = getattr(self, name)
            if isinstance(value, dict):
                object.__setattr__(self, name, cls(**value))


def axial_example():
    """Two facing plates. The ideal axial field excludes fringing and side walls."""
    from ..assemblies.assembly import Assembly, Mount
    from ..components.part.part import Part
    from ..fields.drive import StaticDrive
    from ..geometry.electrodes import Body
    from ..geometry.placement import Placement
    from ..geometry.solids import Box

    plate = Part((Body("Plate", Box(.02, .02, .001)),), group="Bias")
    design = Assembly((Mount("Entrance", plate, Placement(translation_m=(0., 0., -.001))),
                       Mount("Collector", plate, Placement(translation_m=(0., 0., .01)))))
    drives = design.wiring().bind({("Entrance", "Bias"): StaticDrive(10.),
                                   ("Collector", "Bias"): StaticDrive(0.)})
    study = Study(source=Source(center_m=(0., 0., .0005), spread_ev=2., pulse_s=.12e-6),
                  plane=Plane(center_m=(0., 0., .004)), electric="axial",
                  axial_groups=("Entrance/Bias", "Collector/Bias"),
                  bindings=dict(axial=(("Entrance", "Plate", "max"), ("Collector", "Plate", "min"))),
                  points_m=((0., 0., .001), (0., 0., .005), (0., 0., .009)),
                  bounds_m=((-0.012, -.012, -.002), (.012, .012, .012)),
                  replay=Replay("Entrance/Bias", 1.e-8, 0.))
    return design, drives, study
