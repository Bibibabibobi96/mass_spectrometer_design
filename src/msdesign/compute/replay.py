"""One more independent flight from birth, using decisions fixed from earlier evidence."""

from dataclasses import dataclass

from ..fields.timing import Control
from ..particles.events import EVENT_STREAM
from ..particles.release import ParticleRelease
from ..tracing.collisions import CollisionHistory
from ..tracing.motion import PrefixCheck
from ..tracing.observations import Observation
from ..tracing.snapshots import PositionSnapshots
from ..tracing.terminal import State


@dataclass(frozen=True)
class ReplayBasis:
    """Fixed references for the common motion, including waveforms apart from selected times."""

    clock_phase: str
    dynamics: str
    field_coverage: str
    random_stream: tuple[str, str, str] | None

    def __post_init__(self):
        refs = (self.clock_phase, self.dynamics, self.field_coverage)
        if self.random_stream is not None:
            if type(self.random_stream) is not tuple or len(self.random_stream) != 3:
                raise ValueError("须指定随机算法、样本组和序列依据")
            refs += self.random_stream
        if any(type(x) is not str or not x.strip() for x in refs):
            raise ValueError("共同运动条件须有确定依据")


@dataclass(frozen=True, eq=False)
class ReplayPass:
    """Evidence from a single pass. Supply stops through snapshots or observation."""

    source: ParticleRelease
    basis: ReplayBasis
    controls: tuple[Control, ...]
    prefix: tuple[tuple[int, State], ...]
    snapshots: PositionSnapshots | None = None
    observation: Observation | None = None
    collisions: CollisionHistory | None = None

    def __post_init__(self):
        object.__setattr__(self, "controls", tuple(self.controls))
        object.__setattr__(self, "prefix", tuple((pid, state) for pid, state in self.prefix))
        if type(self.basis) is not ReplayBasis or any(type(c) is not Control for c in self.controls):
            raise ValueError("须明确共同运动条件和已固定的控制")
        if self.basis.random_stream and self.basis.random_stream[0] == EVENT_STREAM and self.collisions is None:
            raise ValueError("共同气体随机过程缺少实际碰撞记录")
        if self.collisions is not None:
            history = self.collisions
            if (history.conditions.random_stream != self.basis.random_stream or history.conditions.record is not True
                    or history.events is None or sum(history.counts.values()) != len(history.events)):
                raise ValueError("逐事件重放须有对应的随机依据与完整碰撞记录")
        for data in (self.snapshots, self.observation, self.collisions):
            if data is not None:
                self.source.require_same_births(data.source)
        if self.observation is not None and self.snapshots is not None:
            if self.snapshots.ends is not None and self.snapshots.ends != self.observation.ends:
                raise ValueError("同次飞行的终态证据冲突")

    @property
    def ends(self):
        if self.observation is not None:
            return self.observation.ends
        return None if self.snapshots is None else self.snapshots.ends

    def require(self, source, basis, controls=()):
        source.require_same_births(self.source)
        if self.basis != basis or self.controls != controls:
            raise ValueError("实际运动条件或控制与请求不同")
        return self


def replay(trace, previous: ReplayPass, control: Control, *, basis: ReplayBasis, check: PrefixCheck):
    """Reuse a checked pass or chain another decision. No selection, continuation or retry."""
    if type(control) is not Control:
        raise ValueError("须先选定控制再重放")
    previous.require(check.source, basis, previous.controls)
    before = control.first_effect_s
    if previous.controls:
        last = previous.controls[-1]
        if before <= last.first_effect_s or control.trigger.observed_s < last.first_effect_s:
            raise ValueError("后续控制不得回溯改变先前决定")
        if not any(last.first_effect_s <= t < before for _, t in check.required_keys):
            raise ValueError("后续控制缺少上个控制生效后的共同采样")
        prior = {(a.channel, a.effective_s) for c in previous.controls for a in c.actions}
        if any((a.channel, a.effective_s) in prior for a in control.actions):
            raise ValueError("控制与已确定的动作冲突")
    compare = check.against(previous.prefix, before_s=before, ends=previous.ends)
    controls = (*previous.controls, control)
    result = trace(check.source, controls=controls).require(check.source, basis, controls)
    compare(result.prefix, ends=result.ends)
    if (previous.collisions is None) != (result.collisions is None):
        raise ValueError("重放两侧碰撞证据覆盖不同")
    if previous.collisions is not None:
        previous.collisions.require_prefix(result.collisions, before, check)
    return result
