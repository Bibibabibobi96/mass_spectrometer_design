"""One more independent flight from birth, using decisions fixed from earlier evidence."""

from dataclasses import dataclass

from ..fields.timing import Control
from ..fields.wiring import DriveTable
from ..particles.events import EVENT_STREAM
from ..particles.release import ParticleRelease
from ..tracing.collisions import CollisionHistory
from ..tracing.motion import PrefixCheck, SampledTrack, checked_tracks
from ..tracing.observations import Observation
from ..tracing.snapshots import Snapshots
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
    snapshots: Snapshots | None = None
    observation: Observation | None = None
    collisions: CollisionHistory | None = None
    drives: DriveTable | None = None
    tracks: tuple[SampledTrack, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "controls", tuple(self.controls))
        object.__setattr__(self, "prefix", tuple((pid, state) for pid, state in self.prefix))
        if type(self.basis) is not ReplayBasis or any(type(c) is not Control for c in self.controls):
            raise ValueError("须明确共同运动条件和已固定的控制")
        if self.drives is not None and type(self.drives) is not DriveTable:
            raise ValueError("须按独立通道提供实际生效驱动")
        if self.basis.random_stream and self.basis.random_stream[0] == EVENT_STREAM and self.collisions is None:
            raise ValueError("共同气体随机过程缺少实际碰撞记录")
        for data in (self.snapshots, self.observation, self.collisions):
            if data is not None:
                self.source.require_same_births(data.source)
        if self.observation is not None and self.snapshots is not None:
            if self.snapshots.ends is not None and self.snapshots.ends != self.observation.ends:
                raise ValueError("同次飞行的终态证据冲突")
        if self.collisions is not None:
            self.collisions.require_replay(self.basis.random_stream, self.ends)
        origins = [m.origin for m in (self.observation, self.snapshots) if m is not None and m.origin is not None]
        if self.tracks is not None:
            tracks = checked_tracks(self.source, self.tracks)
            if tracks:
                origins.append(tracks[0].origin)
            if tuple(t.end for t in tracks) != self.ends:
                raise ValueError("轨迹与同次追踪的终态不符")
            object.__setattr__(self, "tracks", tracks)
        for origin in origins[1:]:
            origins[0].require_same(origin)

    @property
    def ends(self):
        if self.observation is not None:
            return self.observation.ends
        return None if self.snapshots is None else self.snapshots.ends

    def require(self, source, basis, controls=(), *, drives=None):
        source.require_same_births(self.source)
        if self.basis != basis or self.controls != controls:
            raise ValueError("实际运动条件或控制与请求不同")
        if self.drives != drives:
            raise ValueError("实际生效驱动与请求不符")
        return self


def replay(trace, previous: ReplayPass, control: Control, *, basis: ReplayBasis, check: PrefixCheck,
           resolve_drives=None):
    """Reuse a checked pass or chain another decision. No selection, continuation or retry."""
    if type(control) is not Control:
        raise ValueError("须先选定控制再重放")
    def expected(controls):
        if resolve_drives is None:
            return None
        table = resolve_drives(controls)
        if type(table) is not DriveTable:
            raise ValueError("控制必须解析到实际输入通道")
        return table

    previous.require(check.source, basis, previous.controls, drives=expected(previous.controls))
    before = control.first_effect_s
    if previous.controls:
        last = previous.controls[-1]
        if before <= last.first_effect_s or control.trigger.observed_s < last.first_effect_s:
            raise ValueError("后续控制不得回溯改变先前决定")
        if not any(last.first_effect_s < t < before for _, t in check.required_keys):
            raise ValueError("后续控制缺少上个控制生效后的共同采样")
        prior = {(a.channel, a.effective_s) for c in previous.controls for a in c.actions}
        if any((a.channel, a.effective_s) in prior for a in control.actions):
            raise ValueError("控制与已确定的动作冲突")
    compare = check.against(previous.prefix, before_s=before, ends=previous.ends,
                            after_s=previous.controls[-1].first_effect_s if previous.controls else None)
    controls = (*previous.controls, control)
    drives = expected(controls)
    result = trace(check.source, controls=controls).require(check.source, basis, controls, drives=drives)
    compare(result.prefix, ends=result.ends)
    if (previous.collisions is None) != (result.collisions is None):
        raise ValueError("重放两侧碰撞证据覆盖不同")
    if previous.collisions is not None:
        previous.collisions.require_prefix(result.collisions, before, check)
    return result
