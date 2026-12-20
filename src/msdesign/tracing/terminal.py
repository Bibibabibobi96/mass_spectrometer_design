"""What is known at the end of one particle's recorded motion."""

from dataclasses import dataclass, KW_ONLY
from enum import StrEnum

from ..particles.release import id64
from ..physics.quantities import boolean, real64, vector


@dataclass(frozen=True, slots=True)
class State:
    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]

    def __post_init__(self):
        object.__setattr__(self, "time_s", real64(self.time_s))
        object.__setattr__(self, "position_m", vector(self.position_m, 3))
        object.__setattr__(self, "velocity_m_s", vector(self.velocity_m_s, 3))


class StopReason(StrEnum):
    PLANE = "plane"
    CONTACT = "contact"
    REACTION = "reaction"
    APERTURE = "aperture"
    DOMAIN_EXIT = "domain_exit"
    DURATION = "duration"
    STATIONARY = "stationary"
    SOLVER_FAILURE = "solver_failure"
    UNKNOWN = "unknown"


class Loss(StrEnum):
    ABSORBED = "absorbed"
    APERTURE = "aperture"


class ParticleStatus(StrEnum):
    """Observed status, independent of the reason the run ended."""
    ACTIVE = "active"
    STOPPED = "stopped"
    FROZEN = "frozen"
    STUCK = "stuck"
    DISAPPEARED = "disappeared"
    UNKNOWN = "unknown"


class BoundaryKind(StrEnum):
    UNKNOWN = "unknown"
    ELECTRODE = "electrode"
    WALL = "wall"
    OUTER = "outer"


class Attribution(StrEnum):
    MODEL = "model"
    SELECTION = "selection"
    GRID = "grid"
    CONTROL = "control"
    DOMAIN = "domain"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


def boundary_key(target):
    if (not isinstance(target, (tuple, list)) or len(target) != 2
            or not all(type(v) is str and v.strip() for v in target)):
        raise ValueError("Identify boundary by instance and body")
    return tuple(target)


@dataclass(frozen=True, slots=True)
class BoundaryEvent:
    """Last witnessed interaction. Target is (installed instance, body or boundary name)."""
    time_s: float
    kind: BoundaryKind
    basis: Attribution
    target: tuple[str, str] | None = None
    reflected: bool = False

    def __post_init__(self):
        object.__setattr__(self, "time_s", real64(self.time_s))
        object.__setattr__(self, "kind", BoundaryKind(self.kind))
        object.__setattr__(self, "basis", Attribution(self.basis))
        object.__setattr__(self, "reflected", boolean(self.reflected))
        if self.target is not None:
            object.__setattr__(self, "target", boundary_key(self.target))
        if (self.target is None) != (self.basis in (Attribution.UNKNOWN, Attribution.AMBIGUOUS)):
            raise ValueError("Unknown or ambiguous identity cannot specify boundary")
        if self.kind is BoundaryKind.UNKNOWN and self.target is not None:
            raise ValueError("Unknown boundary type cannot identify body")
        if self.basis is Attribution.DOMAIN and self.kind is not BoundaryKind.OUTER:
            raise ValueError("Domain position does not prove solid identity")
        if self.kind == BoundaryKind.OUTER and self.reflected:
            raise ValueError("Reflection cannot be a domain exit")


@dataclass(frozen=True, slots=True)
class Contact:
    """Incident state, distinct from the outgoing state or the last reported sample."""
    particle_id: int
    event: BoundaryEvent
    incident: State
    surface: tuple[str, str]
    normal: tuple[float, float, float]
    action: str

    def __post_init__(self):
        object.__setattr__(self, "particle_id", id64(self.particle_id))
        object.__setattr__(self, "surface", boundary_key(self.surface))
        object.__setattr__(self, "normal", vector(self.normal, 3))
        if (self.incident.time_s != self.event.time_s or self.action not in ("stop", "reflect", "absorb")
                or self.event.reflected != (self.action == "reflect")
                or abs(sum(x*x for x in self.normal)-1) > 1e-12):
            raise ValueError("Inconsistent contact time, unit normal or action")


@dataclass(frozen=True, slots=True)
class TrackEnd:
    """Independent evidence. Stop time can be unknown or later than the last reliable state."""

    particle_id: int
    reason: StopReason
    _: KW_ONLY
    complete: bool
    last: State | None = None
    stop_s: float | None = None
    loss: Loss | None = None
    status: ParticleStatus = ParticleStatus.UNKNOWN
    boundary: BoundaryEvent | None = None

    def __post_init__(self):
        object.__setattr__(self, "particle_id", id64(self.particle_id))
        object.__setattr__(self, "reason", StopReason(self.reason))
        object.__setattr__(self, "complete", boolean(self.complete))
        object.__setattr__(self, "status", ParticleStatus(self.status))
        if self.last is not None and type(self.last) is not State:
            raise ValueError("Final position and velocity must be simultaneous")
        if self.stop_s is not None:
            object.__setattr__(self, "stop_s", real64(self.stop_s))
            if self.last is not None and self.last.time_s > self.stop_s:
                raise ValueError("Final state after stop")
        if self.loss is not None:
            object.__setattr__(self, "loss", Loss(self.loss))
            expected = StopReason.CONTACT if self.loss is Loss.ABSORBED else StopReason.APERTURE
            if self.reason is not expected:
                raise ValueError("Loss criterion incompatible with stop reason")
        if self.status in (ParticleStatus.FROZEN, ParticleStatus.STUCK, ParticleStatus.DISAPPEARED,
                           ParticleStatus.STOPPED) and self.reason in (StopReason.DURATION, StopReason.PLANE):
            raise ValueError("Stopped particle cannot be reported in flight")
        if self.status is ParticleStatus.ACTIVE and (
                self.reason not in (StopReason.DURATION, StopReason.PLANE) or self.stop_s is None
                or self.last is None or self.last.time_s != self.stop_s):
            raise ValueError("In-flight state requires known cutoff or active stop")
        event = self.boundary
        if event is not None:
            if type(event) is not BoundaryEvent or self.stop_s is None or event.time_s > self.stop_s:
                raise ValueError("Boundary event requires evidence at or before stop")
            if event.reflected and self.reason is StopReason.CONTACT:
                raise ValueError("Reflection cannot imply stopping contact or loss")
            if event.kind is BoundaryKind.OUTER and self.reason is StopReason.DURATION:
                return  # Left the field region but the solver continued in free space.
            if not event.reflected:
                reason = StopReason.DOMAIN_EXIT if event.kind is BoundaryKind.OUTER else StopReason.CONTACT
                if event.time_s != self.stop_s or self.reason is not reason:
                    raise ValueError("Terminal boundary inconsistent with reason or time")

    @property
    def outcome(self):
        """Categorical facts for grouping or pairing. Times and states are compared separately."""
        event = self.boundary
        detail = ((event.kind, event.target, event.basis, event.reflected)
                  if event else (None, None, None, False))
        return self.status, self.reason, self.loss, *detail

    @classmethod
    def at_state(cls, particle_id, reason, time_s, position_m, velocity_m_s, *, loss=None,
                 status=ParticleStatus.UNKNOWN, boundary=None):
        """For a solved stop with complete motion up to that state."""
        state = State(time_s, position_m, velocity_m_s)
        return cls(particle_id, reason, complete=True, last=state, stop_s=state.time_s,
                   loss=loss, status=status, boundary=boundary)


def checked_ends(source, ends):
    ends = tuple(ends)
    if len(ends) != len(source.particle_id):
        raise ValueError("One terminal record required per parent")
    for end, pid, birth in zip(ends, source.particle_id, source.time_s, strict=True):
        if type(end) is not TrackEnd or end.particle_id != pid:
            raise ValueError("Terminal IDs differ from birth row order")
        if ((end.last is not None and end.last.time_s < birth)
                or (end.stop_s is not None and end.stop_s < birth)
                or (end.boundary is not None and end.boundary.time_s < birth)):
            raise ValueError("Termination before birth")
    return ends

