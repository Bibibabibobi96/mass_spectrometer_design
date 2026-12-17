from dataclasses import replace

import numpy as np
import pytest

from msdesign import particles, physics, tracing
from msdesign.analysis.beam import transmission
from msdesign.assemblies.orthogonal_accelerator__multi_reflection_tof import injection_from_oa
from msdesign.components.orthogonal_accelerator import two_zone_field
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.store import read_observations, write_observations
from msdesign.tracing.observations import Observation


def test_oa_mr_handoff_preserves_birth_and_transforms_the_phase_space():
    source = particles.ParticleRelease(
        species=physics.ion(100, 1), time_s=[2e-6], particle_id=[17], weight=[2.5],
        position_m=[[.0001, .0002, .001]], velocity_m_s=[[3, 5, 0]],
    )
    field = two_zone_field(gaps_m=(.004, .006), potentials_v=(100, 50, 0), drift_m=.002)
    oa_obs = tracing.trace_reference(source, field=field, plane_z_m=.012, direction=1,
                                     duration_s=5e-6)
    placement = Placement([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [.1, -.02, .03])
    launch = injection_from_oa(source, oa_obs, placement)
    x, y, z = oa_obs.position_m[0]
    vx, vy, vz = oa_obs.velocity_m_s[0]
    assert launch.source is source and launch.oa_observation is oa_obs
    assert launch.entrance.time_s == pytest.approx(oa_obs.time_s)
    assert launch.entrance.position_m[0] == pytest.approx([.1 + x, -.02 + z, .03 - y])
    assert launch.entrance.velocity_m_s[0] == pytest.approx([vx, vz, -vy])
    assert launch.entrance.particle_id.tolist() == [17]
    assert launch.entrance.weight.tolist() == [2.5]
    mr_obs = replace(oa_obs, source=launch.entrance, time_s=oa_obs.time_s + 4e-6)
    with pytest.raises(ValueError, match="母群"):
        launch.tof_s(oa_obs)
    assert launch.tof_s(mr_obs) == pytest.approx(4e-6 + oa_obs.tof_s())
    with pytest.raises(ValueError, match="覆盖不足"):
        injection_from_oa(source, replace(oa_obs, complete=False), placement)


def test_offset_rectangular_plane_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    from research.compact_mr.compare import compare

    plane = ObservationPlane("detector", (0.5, 0.125, 0.25), "mr", normal=(0, 1, 0),
                             width_axis=(1, 0, 0), half_widths_m=(0.125, 0.0625))
    assert plane.in_aperture((0.625, 0.125, 0.3125))
    assert not plane.in_aperture((0.625, 0.125, 0.375))
    source = particles.ParticleRelease(
        species=physics.ion(100, 1), time_s=[0, 0], particle_id=[10, 11], weight=[1, 3],
        position_m=np.zeros((2, 3)), velocity_m_s=np.zeros((2, 3)),
    )
    obs = Observation((plane,), (1,), True, [10, 11], [1e-6, 2e-6],
                      [[0.5, 0.125, 0.25], [0.625, 0.125, 0.375]],
                      [[0, 1, 0], [0, 1, 0]], [0, 0], [1, 1], [1, 1],
                      ["observed", "lost"], source=source)
    assert transmission(source, obs) == 0.25
    write_observations(tmp_path / "detector", source, obs)
    loaded_source, loaded_obs = read_observations(tmp_path / "detector")
    assert loaded_obs.planes == (plane,)
    assert transmission(loaded_source, loaded_obs) == 0.25

    compact = replace(plane, center_m=(.3, .075, .15), half_widths_m=(.075, .0375))
    scaled = replace(obs, planes=(compact,), position_m=obs.position_m*.6, time_s=obs.time_s*.6)
    write_observations(tmp_path / "scaled", source, scaled)
    assert compare(tmp_path / "detector", tmp_path / "scaled")["max_ratio_error"] == pytest.approx(0.)
    reversed_source = source.batch([11, 10])
    reordered = replace(scaled, source=reversed_source, terminal_reason=scaled.terminal_reason[::-1])
    write_observations(tmp_path / "reordered", reversed_source, reordered)
    assert compare(tmp_path / "detector", tmp_path / "reordered")["max_ratio_error"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="母群"):
        transmission(reversed_source, scaled)

    wider = replace(scaled, planes=(replace(compact, half_widths_m=(.1, .1)),))
    write_observations(tmp_path / "wider", source, wider)
    with pytest.raises(ValueError, match="孔径"):
        compare(tmp_path / "detector", tmp_path / "wider")
    for name, data in (("a", obs), ("b", scaled)):
        write_observations(tmp_path / name, source, replace(data, terminal_reason=("observed", "data_missing")))
    with pytest.raises(ValueError, match="缺测"):
        compare(tmp_path / "a", tmp_path / "b")


def test_projected_focus_uses_outward_speed():
    from msdesign.components.orthogonal_accelerator import focus_distance_m
    # In a 2 mm drift both arrive at 3 us.
    assert focus_distance_m([0, .001], [1e-6, 2e-6], [1000, 2000]) == pytest.approx(.002)
    with pytest.raises(ValueError):
        focus_distance_m([0, .001], [1e-6, 2e-6], [1000, 1000])
