"""由 OA 有效过面事件建立 MR 入口，保留原始出生和实验时钟。"""

from dataclasses import dataclass

import numpy as np

from ...geometry.placement import Placement
from ...particles.release import ParticleRelease


@dataclass(frozen=True)
class MRLaunch:
    source: ParticleRelease
    entrance: ParticleRelease
    oa_observation: object

    def tof_s(self, mr_observation):
        """按稳定 ID 从真实出生计算 MR 到达的总飞行时间。"""
        self.entrance.require_same_births(mr_observation.source)
        rows = self.source.rows_for(mr_observation.particle_id, coverage="events")
        return mr_observation.time_s - self.source.time_s[rows]


def injection_from_oa(source, obs, placement: Placement) -> MRLaunch:
    """在已选 OA 面上取每个母粒子的首次有效事件，并刚体变换至 MR 坐标。"""
    obs.require_recorded_window()
    obs.source.require_same_births(source)
    if obs.event_scope()[2] not in (None, 1):
        raise ValueError("入口要求第一次有效穿面")
    events = np.flatnonzero(obs.crossing == 1)
    events = events[np.argsort(obs.parent_rows[events])]
    parents = obs.parent_rows[events]
    entrance = ParticleRelease(
        species=source.species, cohort=source.cohort,
        particle_id=obs.particle_id[events], weight=source.weight[parents],
        time_s=obs.time_s[events], position_m=placement.position(obs.position_m[events]),
        velocity_m_s=placement.vector(obs.velocity_m_s[events]),
    )
    return MRLaunch(source, entrance, obs)
