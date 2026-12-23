"""One more independent flight from birth, using decisions fixed from earlier evidence."""

from dataclasses import dataclass

import numpy as np

from ..fields.drive import invariant_shift
from ..fields.timing import Control
from ..fields.wiring import DriveTable
from ..physics.quantities import boolean, immutable, real64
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
                raise ValueError("Specify random algorithm, sample group and sequence basis")
            refs += self.random_stream
        if any(type(x) is not str or not x.strip() for x in refs):
            raise ValueError("Common motion requires definite basis")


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
            raise ValueError("Specify common motion conditions and fixed controls")
        if self.drives is not None and type(self.drives) is not DriveTable:
            raise ValueError("Provide effective drives per independent channel")
        if self.basis.random_stream and self.basis.random_stream[0] == EVENT_STREAM and self.collisions is None:
            raise ValueError("Missing collision records for common random gas process")
        for data in (self.snapshots, self.observation, self.collisions):
            if data is not None:
                self.source.require_same_births(data.source)
        if self.observation is not None and self.snapshots is not None:
            if self.snapshots.ends is not None and self.snapshots.ends != self.observation.ends:
                raise ValueError("Conflicting termination evidence within flight")
        if self.collisions is not None:
            self.collisions.require_replay(self.basis.random_stream, self.ends)
        origins = [m.origin for m in (self.observation, self.snapshots) if m is not None and m.origin is not None]
        if self.tracks is not None:
            tracks = checked_tracks(self.source, self.tracks)
            if tracks:
                origins.append(tracks[0].origin)
            if tuple(t.end for t in tracks) != self.ends:
                raise ValueError("Tracks and termination differ within flight")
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
            raise ValueError("Actual motion or controls differ from request")
        if self.drives != drives:
            raise ValueError("Effective drives differ from request")
        return self


def translated_arrivals(previous: ReplayPass, incidents, source, *, shift_s, basis, drives,
                        stationary_independent):
    """Translate observed times only, preserving rows and the original statistical sample.

    The caller must establish independent motion and time-invariant non-electrical
    conditions. Only static supplies and continuous fixed carriers are certified here.
    """
    dt = real64(shift_s)
    if (not boolean(stationary_independent) or previous.observation is not incidents.observation
            or incidents.gate_s is not None or drives is None or previous.collisions is not None
            or basis.random_stream is not None):
        raise ValueError("Require independent deterministic motion and ungated observations")
    previous.require(previous.source, basis, drives=drives)
    previous.source.shifted(time_s=dt).require_same_births(source)
    if not invariant_shift(drives.channels.values(), dt):
        raise ValueError("Unproven equivalence of the full drive history")
    times = incidents.time_s+dt
    if (not np.all(np.isfinite(times)) or
            len(np.unique(times)) != len(np.unique(incidents.time_s))):
        raise ValueError("Translation lost event timing precision")
    return immutable(times)


def replay(trace, previous: ReplayPass, control: Control, *, basis: ReplayBasis, check: PrefixCheck,
           resolve_drives=None):
    """Reuse a checked pass or chain another decision. No selection, continuation or retry."""
    if type(control) is not Control:
        raise ValueError("Select control before replay")
    def expected(controls):
        if resolve_drives is None:
            return None
        table = resolve_drives(controls)
        if type(table) is not DriveTable:
            raise ValueError("Resolve controls to actual input channels")
        return table

    previous.require(check.source, basis, previous.controls, drives=expected(previous.controls))
    before = control.first_effect_s
    if previous.controls:
        last = previous.controls[-1]
        if before <= last.first_effect_s or control.trigger.observed_s < last.first_effect_s:
            raise ValueError("Later control cannot change earlier decisions")
        if not any(last.first_effect_s < t < before for _, t in check.required_keys):
            raise ValueError("Missing common sampling after previous control")
        prior = {(a.channel, a.effective_s) for c in previous.controls for a in c.actions}
        if any((a.channel, a.effective_s) in prior for a in control.actions):
            raise ValueError("Control conflicts with established action")
    compare = check.against(previous.prefix, before_s=before, ends=previous.ends,
                            after_s=previous.controls[-1].first_effect_s if previous.controls else None)
    controls = (*previous.controls, control)
    drives = expected(controls)
    result = trace(check.source, controls=controls).require(check.source, basis, controls, drives=drives)
    compare(result.prefix, ends=result.ends)
    if (previous.collisions is None) != (result.collisions is None):
        raise ValueError("Collision evidence coverage differs across replay")
    if previous.collisions is not None:
        previous.collisions.require_prefix(result.collisions, before, check)
    return result
