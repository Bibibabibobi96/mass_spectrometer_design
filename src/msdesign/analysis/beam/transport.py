"""Weighted, synchronous gas-frame observables. No fitting across losses or missing rows."""

from typing import NamedTuple

import numpy as np

from ...physics.kinematics import BOLTZMANN_J_K, kinetic_energy_j
from ...physics.quantities import array64, immutable, real64, vector
from ...tracing.snapshots import SampleStatus
from ..fields.quality import electric_work_j
from ..optics.phase_space import linear_trend
from ..statistics import Moments, moments


class ThermalSpread(NamedTuple):
    relative_velocity: Moments
    temperature_tensor_k: np.ndarray
    drift_energy_j: float
    random_energy_j: float


def thermal_spread(species, velocity_m_s, *, flow_m_s, weights):
    """Second moments about the ion mean retain unresolved RF and shear."""
    v = array64(velocity_m_s)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("Provide velocity rows for one simultaneous population")
    stats = moments(v-vector(flow_m_s, 3), weights=weights)
    tensor = stats.covariance*(species.mass_kg/BOLTZMANN_J_K)
    return ThermalSpread(stats, immutable(tensor), float(kinetic_energy_j(species, stats.mean)),
                         float(.5*BOLTZMANN_J_K*np.trace(tensor)))


class Drift(NamedTuple):
    drift_m_s: float
    longitudinal_m2_s: float
    transverse_m2_s: float
    mobility_m2_v_s: float | None
    reduced_mobility_m2_v_s: float | None
    reduced_field_v_m2: float
    residual_rms: tuple[float, float, float]


def drift(snapshots, *, gas, axis, field_v_m, reference_density_m3):
    """Uniform bath and signed axial field. Slopes over the supplied common time window."""
    a = np.array(vector(axis, 3))
    e, n0 = real64(field_v_m), real64(reference_density_m3)
    t = snapshots.time_s
    if (len(t) < 2 or not gas.density_m3 or n0 <= 0 or not np.linalg.norm(a)
            or not np.all(snapshots.status == SampleStatus.PRESENT)):
        raise ValueError("Require a nonempty bath, axis and complete time series for every birth")
    a /= np.linalg.norm(a)
    w = snapshots.source.weight[snapshots.parent_rows]
    snapshots.source.require_population()
    means, longitudinal, transverse = [], [], []
    for x in snapshots.position_m:
        s = moments(x, weights=w)
        means.append(s.mean @ a)
        longitudinal.append(a @ s.covariance @ a)
        transverse.append(np.trace(s.covariance)-longitudinal[-1])
    v, dl, dt = (linear_trend(t, y, weights=np.ones(len(t))) for y in (means, longitudinal, transverse))
    speed = v.slope - float(a @ gas.velocity_m_s)
    k = speed/e if e else None
    return Drift(speed, dl.slope/2, dt.slope/4, k, None if k is None else k*gas.density_m3/n0,
                 e/gas.density_m3, (v.residual_sigma, dl.residual_sigma, dt.residual_sigma))


class Cooling(NamedTuple):
    population_initial_j: float
    retained_initial_j: float
    retained_final_j: float

    @property
    def selection_j(self):
        return self.retained_initial_j-self.population_initial_j

    @property
    def motion_j(self):
        return self.retained_final_j-self.retained_initial_j


def cooling(source, particle_ids, final_velocity_m_s, *, flow_m_s):
    """Split changes since birth into selection and motion in one fixed reference frame."""
    source.require_population()
    rows = source.rows_for(particle_ids, coverage="subset")
    frame = vector(flow_m_s, 3)
    initial = kinetic_energy_j(source.species, source.velocity_m_s-frame)
    v = array64(final_velocity_m_s)
    if v.shape != (len(rows), 3):
        raise ValueError("Pair retained IDs with final velocity rows")
    final = kinetic_energy_j(source.species, v-frame)
    w = source.weight
    return Cooling(*(float(moments(k, weights=weights).mean[0])
                     for k, weights in ((initial, w), (initial[rows], w[rows]), (final, w[rows]))))


def collision_work_j(history, ends):
    """Signed kinetic jumps over whole recorded flights, in birth order, laboratory frame."""
    if ends is None or tuple(e.particle_id for e in ends) != tuple(history.source.particle_id):
        raise ValueError("Supply the corresponding ends in birth order")
    history.require_replay(history.conditions.random_stream, ends)
    species = history.source.species
    work = np.zeros(len(ends))
    rows = history.source.rows_for((e.particle_id for e in history.events), coverage="events")
    for row, event in zip(rows, history.events, strict=True):
        if event.result.primary_m_s is None or event.result.products:
            raise ValueError("Changing particle identity requires a product energy balance")
        work[row] += (kinetic_energy_j(species, event.result.primary_m_s)
                      - kinetic_energy_j(species, event.incoming_m_s))
    return immutable(work)


class EnergyBalance(NamedTuple):
    kinetic_change_j: float
    electric_j: dict[str, float]
    collisions_j: float
    other_j: float
    residual_j: float


def energy_balance(species, *, initial_m_s, final_m_s, positions_m, fields_v_m, collisions_j, other_j):
    """One path with resolved edges. Use one total field or a disjoint decomposition."""
    if not fields_v_m or any(type(k) is not str or not k.strip() for k in fields_v_m):
        raise ValueError("Specify the actual field or its named contributions")
    collision, other = map(real64, (collisions_j, other_j))
    k = kinetic_energy_j(species, [vector(v, 3) for v in (initial_m_s, final_m_s)])
    change = float(k[1]-k[0])
    work = {key: float(electric_work_j(species.charge_c, positions_m, e)[-1]) for key, e in fields_v_m.items()}
    return EnergyBalance(change, work, collision, other, change-sum(work.values())-collision-other)
