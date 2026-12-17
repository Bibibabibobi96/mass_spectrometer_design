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
    APERTURE = "aperture"
    DOMAIN_EXIT = "domain_exit"
    DURATION = "duration"
    STATIONARY = "stationary"
    SOLVER_FAILURE = "solver_failure"
    UNKNOWN = "unknown"


class Loss(StrEnum):
    ABSORBED = "absorbed"
    APERTURE = "aperture"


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

    def __post_init__(self):
        object.__setattr__(self, "particle_id", id64(self.particle_id))
        object.__setattr__(self, "reason", StopReason(self.reason))
        object.__setattr__(self, "complete", boolean(self.complete))
        if self.last is not None and type(self.last) is not State:
            raise ValueError("末状态须保留同一时刻的位置和速度")
        if self.stop_s is not None:
            object.__setattr__(self, "stop_s", real64(self.stop_s))
            if self.last is not None and self.last.time_s > self.stop_s:
                raise ValueError("末状态不能晚于停止时刻")
        if self.loss is not None:
            object.__setattr__(self, "loss", Loss(self.loss))
            expected = StopReason.CONTACT if self.loss is Loss.ABSORBED else StopReason.APERTURE
            if self.reason is not expected:
                raise ValueError("损失判据与停止原因不相容")

    @classmethod
    def at_state(cls, particle_id, reason, time_s, position_m, velocity_m_s, *, loss=None):
        """For a solved stop with complete motion up to that state."""
        state = State(time_s, position_m, velocity_m_s)
        return cls(particle_id, reason, complete=True, last=state, stop_s=state.time_s, loss=loss)


def checked_ends(source, ends):
    ends = tuple(ends)
    if len(ends) != len(source.particle_id):
        raise ValueError("每个母粒子须有一条终态记录")
    for end, pid, birth in zip(ends, source.particle_id, source.time_s, strict=True):
        if type(end) is not TrackEnd or end.particle_id != pid:
            raise ValueError("终态 ID 与出生母群行序不符")
        if ((end.last is not None and end.last.time_s < birth)
                or (end.stop_s is not None and end.stop_s < birth)):
            raise ValueError("终态早于出生")
    return ends

