"""由 OA 有效过面事件建立 MR 入口，保留原始出生和实验时钟。"""

from dataclasses import dataclass

import numpy as np

from ...analysis.beam import transmission
from ...geometry.placement import Placement
from ...particles.release import ParticleRelease, particle_release


@dataclass(frozen=True)
class MRLaunch:
    source: ParticleRelease
    entrance: ParticleRelease
    oa_observation: object

    def tof_s(self, mr_observation):
        """按稳定 ID 从真实出生计算 MR 到达的总飞行时间。"""
        birth = dict(zip(self.source.particle_id, self.source.time_s, strict=True))
        return mr_observation.time_s - np.fromiter(
            (birth[particle_id] for particle_id in mr_observation.particle_id), dtype=np.float64,
            count=len(mr_observation.particle_id),
        )


def injection_from_oa(source, obs, placement: Placement) -> MRLaunch:
    """在已选 OA 面上取每个母粒子的首次有效事件，并刚体变换至 MR 坐标。"""
    transmission(source, obs)
    index_by_id = {particle_id: index for index, particle_id in enumerate(source.particle_id)}
    indices = sorted(np.flatnonzero(obs.event_mask()), key=lambda index: obs.time_s[index])
    first = {}
    for index in indices:
        first.setdefault(obs.particle_id[index], index)
    events = np.array([first[particle_id] for particle_id in source.particle_id
                       if particle_id in first], dtype=np.intp)
    parents = np.fromiter((index_by_id[particle_id] for particle_id in obs.particle_id[events]),
                          dtype=np.intp, count=len(events))
    entrance = particle_release(
        species=source.species, particle_id=obs.particle_id[events], weight=source.weight[parents],
        time_s=obs.time_s[events], position_m=placement.position(obs.position_m[events]),
        velocity_m_s=placement.velocity(obs.velocity_m_s[events]),
    )
    return MRLaunch(source, entrance, obs)
