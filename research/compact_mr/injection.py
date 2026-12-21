"""Audit archived OA crossings at MR entry preserving births and experiment clock."""

from dataclasses import dataclass, replace

import numpy as np

from msdesign.geometry.placement import Placement
from msdesign.particles.release import ParticleRelease


@dataclass(frozen=True)
class MRLaunch:
    source: ParticleRelease
    entrance: ParticleRelease
    oa_observation: object

    def tof_s(self, mr_observation):
        """Compute total flight time to MR from actual births by stable ID."""
        self.entrance.require_same_births(mr_observation.source)
        rows = self.source.rows_for(mr_observation.particle_id, coverage="events")
        return mr_observation.time_s - self.source.time_s[rows]


def injection_from_oa(source, obs, placement: Placement) -> MRLaunch:
    """Transform the first valid event per parent on the selected OA plane to MR coordinates."""
    obs.require_recorded_window()
    obs.source.require_same_births(source)
    if obs.event_scope()[2] not in (None, 1):
        raise ValueError("Entrance requires first valid crossing")
    events = np.flatnonzero(obs.crossing == 1)
    events = events[np.argsort(obs.parent_rows[events])]
    parents = obs.parent_rows[events]
    entrance = replace(
        source, state_kind="crossing",
        particle_id=obs.particle_id[events], weight=source.weight[parents],
        time_s=obs.time_s[events], position_m=placement.position(obs.position_m[events]),
        velocity_m_s=placement.vector(obs.velocity_m_s[events]),
    )
    return MRLaunch(source, entrance, obs)
