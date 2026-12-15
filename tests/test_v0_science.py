from dataclasses import replace
from math import sqrt
import subprocess
import sys

import numpy as np
import pytest

from msdesign import particles, physics, tracing
from msdesign.analysis.beam import transmission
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
    return particles.particle_release(species=species, particle_id=[17], weight=[1.0],
                                      time_s=[birth], position_m=[[0, 0, z]],
                                      velocity_m_s=[[0, 0, vz]])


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
    assert abs(obs.tof_s(release)[0] - expected) < 2e-10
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


def counted_observation():
    release = particles.particle_release(
        species=physics.ion(100, 1), particle_id=[17, 23, 41], weight=[1, 2, 1],
        time_s=[1e-6, 2e-6, 3e-6], position_m=np.zeros((3, 3)), velocity_m_s=np.zeros((3, 3)),
    )
    plane = ObservationPlane("exit", 0.01, instance="fixture", radius_m=0.001)
    obs = Observation((plane,), (1,), True, [23, 17, 17], [5e-6, 6e-6, 7e-6],
                      [[0, 0, 0.01]] * 3, [[0, 0, -2], [0, 0, 2], [0, 0, 3]],
                      [0] * 3, [-1, 1, 1], [1, 1, 2],
                      ["observed", "domain_exit", "lost"])
    return release, obs


def test_transmission_counting():
    release, obs = counted_observation()
    assert transmission(release, obs) == 0.25
    assert obs.tof_s(release) == pytest.approx([3e-6, 5e-6, 6e-6])
    assert obs.select(plane=("fixture", "exit"), direction=1, crossing=2).particle_id.tolist() == [17]
    assert transmission(release, obs.select(plane="exit", direction=1, crossing=3)) == 0
    with pytest.raises(ValueError, match="覆盖不足"):
        transmission(release, replace(obs, complete=False))
    with pytest.raises(ValueError, match="ID"):
        transmission(release, replace(obs, particle_id=[99, 17, 17]))


def test_parquet_offline(tmp_path):
    pytest.importorskip("pyarrow")
    release, obs = counted_observation()
    data = tmp_path / "counted"
    write_observations(data, release, obs)
    with pytest.raises(FileExistsError):
        write_observations(data, release, obs)
    assert {file.name for file in data.iterdir()} == {"particles.parquet", "events.parquet"}
    loaded_release, loaded_obs = read_observations(data)
    assert np.array_equal(loaded_release.particle_id, [17, 23, 41])
    assert loaded_obs.terminal_reason[-1] == TerminalReason.LOST
    assert loaded_obs.planes == obs.planes
    assert transmission(loaded_release, loaded_obs) == 0.25
    code = """
import sys
sys.modules['msdesign.tracing.reference'] = None
sys.modules['scipy.integrate'] = None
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

