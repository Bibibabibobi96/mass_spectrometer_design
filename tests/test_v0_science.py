from dataclasses import replace
from math import sqrt
import subprocess
import sys

import numpy as np
import pytest

from msdesign import particles, physics, tracing
from msdesign.analysis.beam import final_transmission, transmission
from msdesign.components import orthogonal_accelerator as oa
from msdesign.fields.electric import AxialField
from msdesign.geometry.shapes import ObservationPlane
from msdesign.store import read_observations, write_observations
from msdesign.tracing.observations import Observation
from msdesign.tracing.terminal import TerminalReason

E = 1.602176634e-19
U = 1.66053906660e-27
ME = 9.1093837015e-31


def source(species, z=0.0, birth=0.0, vz=0.0):
    return particles.ParticleRelease(species=species, particle_id=[17], weight=[1.0],
                                      time_s=[birth], position_m=[[0, 0, z]],
                                      velocity_m_s=[[0, 0, vz]])


def test_physical_inputs_are_promoted_before_arithmetic_and_ids_stay_exact():
    species = physics.ion(np.float32(100), np.int32(-1))
    assert species == physics.ion(100, -1)
    assert type(species.charge_to_mass_c_kg) is float

    class DesignSpecies(physics.Species):
        @property
        def charge_to_mass_c_kg(self):
            return 0.  # Same stored mass and charge, different dynamics.

    with pytest.raises(TypeError, match="Species"):
        source(DesignSpecies(species.kind, species.mass_kg, species.charge_c))
    for bad in (True, np.bool_(True), "100", 100j, np.nan, np.inf):
        with pytest.raises(ValueError):
            physics.ion(bad, 1)
    for bad in (True, 1., 0):
        with pytest.raises(ValueError):
            physics.ion(100, bad)
    high = 2**53 + 1
    assert particles.ids([np.uint64(high), 2]).tolist() == [high, 2]
    for bad in ([True, 2], [1., 2], np.array([2**63], dtype=np.uint64), [2**63]):
        with pytest.raises(ValueError):
            particles.ids(bad)
    positions = np.zeros((1, 3), dtype=np.float64)
    baseline = replace(source(species), position_m=positions)
    positions[0, 2] = .002
    changed = replace(baseline, position_m=positions)
    assert baseline.position_m[0, 2] == 0 and changed.position_m[0, 2] == .002
    for name in ("particle_id", "time_s", "weight", "velocity_m_s"):
        column = getattr(baseline, name)
        assert np.shares_memory(column, getattr(changed, name))
        with pytest.raises(ValueError):
            column.setflags(write=True)
    with pytest.raises(ValueError):
        replace(baseline, position_m=[[0, True, 0]])
    with pytest.raises(ValueError):
        replace(baseline, weight=np.array([1+0j]))


@pytest.mark.parametrize("scale,birth", [(1.0, 0.0), (0.5, 0.0), (0.6, 0.0), (1.0, 3e-6)])
def test_two_zone(scale, birth):
    release = source(physics.ion(100, 1), z=scale * 0.001, birth=birth)
    field = oa.two_zone_field(gaps_m=(scale * 0.004, scale * 0.006),
                              potentials_v=(100, 50, 0), drift_m=scale * 0.002)
    obs = tracing.trace_reference(release, field=field, plane_z_m=scale * 0.012, direction=1,
                                  duration_s=5e-6)
    first_speed = sqrt(2 * E * 37.5 / (100 * U))
    exit_speed = sqrt(2 * E * 87.5 / (100 * U))
    expected = scale * (2 * 0.003 / first_speed + 2 * 0.006 / (first_speed + exit_speed)
                        + 0.002 / exit_speed)
    assert abs(obs.tof_s()[0] - expected) < 2e-10
    assert abs(obs.time_s[0] - (birth + expected)) < 2e-10
    assert abs(obs.velocity_m_s[0, 2] - exit_speed) < 2e-4
    assert obs.particle_id.tolist() == [17]
    assert transmission(release, obs) == 1


@pytest.mark.parametrize("species,mass,sign", [(physics.ion(100, 1), 100 * U, 1),
                                               (physics.ion(100, -1), 100 * U, -1),
                                               (physics.electron(), ME, -1)])
def test_signed_uniform(species, mass, sign):
    release = source(species)
    obs = tracing.trace_reference(release, field=AxialField([-0.001, 0.001], [100.0]),
                                  plane_z_m=sign * 0.0001, direction=sign, duration_s=5e-6)
    expected_tof = sqrt(2 * 0.0001 * mass / (100.0 * E))
    assert obs.particle_id.tolist() == [17]
    assert obs.direction.tolist() == [sign]
    assert obs.time_s[0] == pytest.approx(expected_tof, rel=1e-6)
    assert obs.velocity_m_s[0, 2] == pytest.approx(sign * 100.0 * E * expected_tof / mass, rel=1e-6)


def test_birth_on_plane_and_boundary_crossing():
    field = AxialField([0, 0.004, 0.01], [0, 0])
    release = source(physics.ion(100, 1), z=0.004, vz=1000)
    obs = tracing.trace_reference(release, field=field, plane_z_m=0.004, direction=1, duration_s=1e-5)
    assert transmission(release, obs) == 0
    assert obs.terminal_reason == (TerminalReason.DOMAIN_EXIT,)
    release = source(physics.ion(100, 1), vz=1000)
    obs = tracing.trace_reference(release, field=field, plane_z_m=0.004, direction=1, duration_s=1e-5)
    assert obs.crossing.tolist() == [1]
    assert obs.time_s[0] == pytest.approx(4e-6)


def test_final_transmission_keeps_terminal_order():
    release = particles.ParticleRelease(
        species=physics.ion(100, 1), particle_id=[17, 83], weight=[1, 3], time_s=[0, 0],
        position_m=np.zeros((2, 3)), velocity_m_s=[[0, 0, 1000], [0, 0, 500]],
    )
    obs = tracing.trace_reference(release, field=AxialField([0, .002], [0]),
                                  plane_z_m=.001, direction=1, duration_s=1.5e-6)
    selected = obs.select(plane="exit", direction=1)
    assert transmission(release, selected) == .25
    with pytest.raises(ValueError, match="结局未知"):
        final_transmission(release, selected)
    swapped = replace(release, particle_id=[83, 17], weight=[3, 1],
                      velocity_m_s=release.velocity_m_s[::-1])
    with pytest.raises(ValueError, match="母群"):
        final_transmission(swapped, selected)


def counted_observation():
    release = particles.ParticleRelease(
        species=physics.ion(100, 1), particle_id=[17, 23, 41], weight=[1, 2, 1],
        time_s=[1e-6, 2e-6, 3e-6], position_m=np.zeros((3, 3)), velocity_m_s=np.zeros((3, 3)),
    )
    plane = ObservationPlane.axial("exit", 0.01, instance="fixture", radius_m=0.001)
    obs = Observation((plane,), (1,), True, [23, 17, 17], [5e-6, 6e-6, 7e-6],
                      [[0, 0, 0.01]] * 3, [[0, 0, -2], [0, 0, 2], [0, 0, 3]],
                      [0] * 3, [-1, 1, 1], [1, 1, 2],
                      ["observed", "domain_exit", "lost"], source=release)
    return release, obs


def test_batch_rows_preserve_exact_ids_and_original_denominator():
    release, _ = counted_observation()
    low, high = -(2**63), 2**63 - 1
    release = replace(release, cohort="beam", particle_id=[high, low, 0])
    part = release.batch([0, high])
    assert part.particle_id.tolist() == [0, high] and part.cohort == "beam"
    assert part.time_s.tolist() == [3e-6, 1e-6]
    assert release.batch(release.particle_id) is release
    assert release.rows_for([low, low, 0], coverage="events").tolist() == [1, 1, 2]
    assert release.rows_for([0, high, low], coverage="complete").tolist() == [2, 0, 1]
    assert release.batch([]).velocity_m_s.shape == (0, 3)
    for wrong in ([low, low], [1], [True]):
        with pytest.raises(ValueError):
            release.batch(wrong)
    with pytest.raises(ValueError, match="缺少 ID"):
        release.rows_for(part.particle_id, coverage="complete")
    with pytest.raises(ValueError, match="母群"):
        release.require_same_births(part)
    assert release.birth_digest == replace(release).birth_digest
    assert release.birth_digest != replace(release, cohort="second").birth_digest
    assert release.birth_digest != release.batch([low, 0, high]).birth_digest


def test_transmission_counting():
    release, obs = counted_observation()
    with pytest.raises(ValueError):
        replace(obs, complete=1)
    with pytest.raises(ValueError):
        obs.select(plane="exit", direction=True)
    with pytest.raises(ValueError):
        obs.select(plane="exit", direction=1, crossing=1.)
    assert transmission(release, obs) == 0.25
    with pytest.raises(ValueError, match="恰有一个"):
        obs.event_rows_in_birth_order()  # Three events for three particles, but one is absent.
    reordered = replace(obs, particle_id=release.particle_id[[2, 0, 1]])
    assert reordered.event_rows_in_birth_order().tolist() == [1, 2, 0]
    assert obs.tof_s() == pytest.approx([3e-6, 5e-6, 6e-6])
    assert obs.select(plane=("fixture", "exit"), direction=1, crossing=2).particle_id.tolist() == [17]
    assert transmission(release, obs.select(plane="exit", direction=1, crossing=3)) == 0
    with pytest.raises(ValueError, match="覆盖不足"):
        transmission(release, replace(obs, complete=False))
    with pytest.raises(ValueError, match="ID"):
        transmission(release, replace(obs, particle_id=[99, 17, 17]))
    with pytest.raises(ValueError, match="母群"):
        replace(obs, source=None)
    with pytest.raises(ValueError, match="母群"):
        transmission(replace(release, cohort="another"), obs)
    with pytest.raises(ValueError, match="出生"):
        replace(obs, time_s=[0, 6e-6, 7e-6])


def test_parquet_offline(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    release, obs = counted_observation()
    high = 2**53
    release = replace(release, particle_id=[high + 1, 23, high], cohort="first")
    obs = replace(obs, source=release, particle_id=[23, high + 1, high + 1])
    data = tmp_path / "counted"
    write_observations(data, release, obs)
    with pytest.raises(FileExistsError):
        write_observations(data, release, obs)
    assert {file.name for file in data.iterdir()} == {"particles.parquet", "events.parquet"}
    loaded_release, loaded_obs = read_observations(data)
    assert loaded_release.cohort == "first" and loaded_obs.source is loaded_release
    with pytest.raises(ValueError, match="母群"):
        read_observations(data, source=replace(release, cohort="second"))
    assert loaded_release.particle_id.tolist() == [high + 1, 23, high]
    assert loaded_obs.particle_id.tolist() == [23, high + 1, high + 1]
    assert loaded_obs.terminal_reason[-1] == TerminalReason.LOST
    assert loaded_obs.planes == obs.planes
    assert transmission(loaded_release, loaded_obs) == 0.25
    with pytest.raises(ValueError, match="结局未知.*ID 23.*domain_exit"):
        final_transmission(release, loaded_obs)
    resolved = replace(loaded_obs, terminal_reason=("observed", "lost", "lost"))
    assert final_transmission(release, resolved) == 0.25
    other = replace(release, weight=[2, 1, 1])
    with pytest.raises(ValueError, match="母群"):
        write_observations(tmp_path / "unbound", release, replace(obs, source=None))
    with pytest.raises(ValueError, match="母群"):
        write_observations(tmp_path / "mismatch", other, loaded_obs)
    with pytest.raises(ValueError, match="母群"):
        read_observations(data, source=other)
    code = """
import sys
for package in ('msdesign.components', 'msdesign.assemblies', 'msdesign.adapters', 'research', 'cadquery'):
    sys.modules[package] = None
sys.modules['msdesign.tracing.reference'] = None
sys.modules['scipy.integrate'] = None
from msdesign.particles import particle_rng
assert 0 <= particle_rng(41, 12, "release", sample_group="trial").random() < 1
from msdesign.store import read_observations
from msdesign.analysis.beam import transmission
print(transmission(*read_observations(sys.argv[1])))
"""
    result = subprocess.run([sys.executable, "-c", code, str(data)], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == "0.25"
    zero = obs.select(plane="exit", direction=1, crossing=3)
    write_observations(tmp_path / "empty", release, zero)
    assert transmission(*read_observations(tmp_path / "empty")) == 0
    with monkeypatch.context() as old:
        old.setattr("msdesign.store.observations._FORMAT_VERSION", 1)
        write_observations(tmp_path / "legacy", release, zero)
    with pytest.raises(ValueError, match="版本"):
        read_observations(tmp_path / "legacy")

