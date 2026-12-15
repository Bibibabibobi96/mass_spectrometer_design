import numpy as np
import pytest

from msdesign.assemblies.rf_multipole__ion_processor__multi_reflection_tof import (
    IP_COMPATIBLE_FRAME,
    check_connection,
    check_prefix,
    local_position,
    ordered_arrivals,
)
from msdesign.components.ion_processor import occupancy_trigger, outcomes, particle_rng, region
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing.observations import Observation


def release():
    return ParticleRelease(ion(524, 1), [11, 23], [2, 5], [0, 2],
                           np.zeros((2, 3)), np.zeros((2, 3)))


def test_original_and_conditional_denominators():
    summary = outcomes(release(), captured_ids=[11], extracted_ids=[11])
    assert summary["fractions"] == (0.5, 0.5, 1)
    assert summary["weighted_fractions"] == (2 / 7, 2 / 7, 1)
    with pytest.raises(ValueError):
        outcomes(release(), captured_ids=[11], extracted_ids=[23])


def test_occupancy_no_birth_before_clock_and_no_default_trigger():
    p = np.full((2, 2, 3), np.nan)
    mask = lambda position: position[..., 0] > 0
    result = occupancy_trigger(release(), p, [0, 1], window_s=(0, 1), in_capture_region=mask)
    assert result[0] is None
    p[1, 1] = [1, 0, 0]
    with pytest.raises(ValueError, match="出生"):
        occupancy_trigger(release(), p, [0, 1], window_s=(0, 1), in_capture_region=mask)


def test_bath_masks_and_random_restart():
    points = [[0.03, 0, 0], [0.13, 0, 0], [0.13, 0, 0.002], [1, 0, 0]]
    labels = region(points, guide_end_m=0.03, hp_end_m=0.13, radius_m=0.002,
                    query_min_m=[0, -0.01, -0.01], query_max_m=[0.2, 0.01, 0.01])
    assert labels.tolist() == ["hp", "lp", "vacuum", "unavailable"]
    random = particle_rng(100, 23, "collision")
    random.random(5)
    state = random.bit_generator.state
    restored = particle_rng(100, 23, "collision")
    restored.bit_generator.state = state
    np.testing.assert_array_equal(random.random(7), restored.random(7))
    assert particle_rng(100, 23, "collision").random() != particle_rng(100, 23, "source").random()


def test_pose_and_common_prefix_counterexamples():
    point = [0.005, 0.002, 0.004]
    world = IP_COMPATIBLE_FRAME.position(point)
    np.testing.assert_allclose(world, [-0.004, 0.005, 0.0078], atol=1e-16)
    np.testing.assert_allclose(local_position(IP_COMPATIBLE_FRAME, world), point, atol=1e-16)
    end = IP_COMPATIBLE_FRAME, point, [0, 1, 0]
    assert check_connection(end, end, position_tolerance_m=0, angular_tolerance=0) == (0, 0)
    with pytest.raises(ValueError, match="法向"):
        check_connection(end, (IP_COMPATIBLE_FRAME, point, [0, -1, 0]),
                         position_tolerance_m=0, angular_tolerance=0)
    p = [(11, 1, point, [0, 0, 1])]
    check_prefix(p, p, before_s=2, position_atol_m=0, velocity_atol_m_s=0)
    with pytest.raises(ValueError, match="预先规定"):
        check_prefix(p, p, before_s=2, position_atol_m=0, velocity_atol_m_s=0,
                     required_keys=[(11, 1), (12, 1)])
    with pytest.raises(ValueError, match="状态偏差"):
        check_prefix(p, [(11, 1, point, [0, 0, -1])], before_s=2,
                     position_atol_m=0, velocity_atol_m_s=0)


def test_joint_directed_apertures_and_time_order():
    def crossing(name, clock, x, direction):
        return Observation(
            (ObservationPlane(name, 0, radius_m=0.1),), (-1, 1), True,
            [11], [clock], [[x, 0, 0]], [[0, 0, direction]], [0], [direction], [1],
            ("observed", "data_missing"),
        )

    selections = ({"plane": "rf_ip", "direction": 1}, {"plane": "ip_mr", "direction": 1})
    upstream = crossing("rf_ip", 3, 0, 1)
    assert ordered_arrivals(release(), [upstream, crossing("ip_mr", 4, 0, 1)], selections) == (1, 1)
    assert ordered_arrivals(release(), [upstream, crossing("ip_mr", 4, 0.2, 1)], selections) == (1, 0)
    assert ordered_arrivals(release(), [upstream, crossing("ip_mr", 4, 0, -1)], selections) == (1, 0)
    with pytest.raises(ValueError, match="反向"):
        ordered_arrivals(release(), [upstream, crossing("ip_mr", 2, 0, 1)], selections)
