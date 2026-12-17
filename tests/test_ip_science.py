from dataclasses import replace

import numpy as np
import pytest

from msdesign.assemblies.rf_multipole__ion_processor__multi_reflection_tof import (
    IP_COMPATIBLE_FRAME,
    check_prefix,
    ordered_arrivals,
)
from msdesign.components.ion_processor import (
    electrode_drives, functional_checks, occupancy_trigger, outcomes, region,
)
from msdesign.geometry.shapes import ObservationPlane, check_connection
from msdesign.particles import ParticleRelease, particle_rng, particle_rngs
from msdesign.physics import ELEMENTARY_CHARGE_C, ion
from msdesign.tracing.observations import Observation


def release():
    return ParticleRelease(ion(524, 1), [11, 23], [2, 5], [0, 2],
                           np.zeros((2, 3)), np.zeros((2, 3)))


def test_ip_quench_uses_the_same_clock_for_scalar_types():
    baseline = dict(electric=dict(rf_frequency_hz=np.float32(1e6), rf_quench_alignment="requested_time",
                                  rf_peak_to_peak_v=100, guide_rf_peak_to_peak_v=40,
                                  rf_quench_delay_cycles=1),
                    clock=dict(epoch_us=0, rf_phase_rad=0),
                    schedule=dict(capture_end_us=0, transfer_end_us=1, lift_end_us=2))
    point = dict(capture_hp_offset_v=8, hp_aux_capture_relative_v=3, hp_transfer_offset_v=0, capture_lp_offset_v=0, lift_v=10, guide_offset_v=0,
                 extraction_pull_relative_v=-300, extraction_push_relative_v=300,
                 hp_aux_transfer_relative_v=0, lp_outer_relative_v=0, lp_inner_relative_v=0,
                 entrance_lens_v=0, end_lens_relative_v=0, extraction_shield_relative_v=0)
    t = np.float32(2e-6)
    table, pulse = electrode_drives(baseline, point, instance="trap", quench_s=1e-6)
    assert pulse == 2e-6
    before = table.voltages_v(t)
    assert before == table.voltages_v(float(t))
    assert before["trap", "E05"] == pytest.approx(10.)
    assert before["trap", "E07"] == pytest.approx(-40.)
    assert table.voltages_v(pulse)["trap", "E05"] == table.voltages_v(pulse)["trap", "E07"] == -290.
    assert table.voltages_v(1.25e-6)["trap", "E10"] == pytest.approx(1.5625)
    assert table.voltages_v(-1e-6)["trap", "E09"] == 11.
    control, time = electrode_drives(baseline, point, instance="trap", quench_s=None)
    assert time is None and control.voltages_v(pulse)["trap", "E05"] == pytest.approx(60.)


def test_original_and_conditional_denominators():
    summary = outcomes(release(), captured_ids=[11], extracted_ids=[11])
    assert summary["fractions"] == (0.5, 0.5, 1)
    assert summary["weighted_fractions"] == (2 / 7, 2 / 7, 1)
    assert outcomes(release(), captured_ids=[11, 23], extracted_ids=[23],
                    capture_axial_m=[0.13, 0.14], hp_interval_m=(0.03, 0.13))["counts"] == (2, 1, 1)
    assert outcomes(release(), captured_ids=[11], extracted_ids=[23])["fractions"] == (0.5, 0.5, 0)
    with pytest.raises(ValueError):
        outcomes(release(), captured_ids=[11], extracted_ids=[99])


def test_ip_six_functional_conditions():
    metrics = outcomes(release(), captured_ids=[11, 23], extracted_ids=[11, 23])
    acceptance = {
        "minimum_capture_fraction": 0.9, "minimum_extraction_fraction": 0.9,
        "max_hp_mean_kinetic_energy_ev": 1, "max_pre_extraction_axial_sigma_mm": 2,
        "minimum_extraction_mean_energy_ev": 3500, "maximum_extraction_mean_energy_ev": 4500,
    }

    def check(axial, hp=ELEMENTARY_CHARGE_C):
        return functional_checks(metrics, acceptance, hp_mean_energy_j=hp, axial_sigma_m=0.002,
                                 extraction_energy_j=4500 * ELEMENTARY_CHARGE_C,
                                 pre_extraction_axial_m=axial, lp_interval_m=(0.13, 0.21))

    assert len(check([0.17])) == 6 and all(check([0.17]).values())
    assert check(None)["lp_occupation"] is None
    for axial in ([], [0.13], [0.21], [0.17, 0.22]):
        assert check(axial)["lp_occupation"] is False
    with pytest.raises(ValueError, match="非负"):
        check([0.17], hp=-ELEMENTARY_CHARGE_C)


def test_occupancy_no_birth_before_clock_and_no_default_trigger():
    p = np.full((2, 2, 3), np.nan)
    mask = lambda position: position[..., 0] > 0
    def trigger(order):
        return occupancy_trigger(release(), p, [0, 1], particle_ids=order,
                                 window_s=(0, 1), in_capture_region=mask)

    result = trigger([11, 23])
    assert result[0] is None
    p[1, 1] = [1, 0, 0]
    with pytest.raises(ValueError, match="出生"):
        trigger([11, 23])
    assert trigger([23, 11])[2].tolist() == [0, 2]
    for wrong in ([11], [11, 11], [11, 99]):
        with pytest.raises(ValueError):
            trigger(wrong)

    # A different floating-point reduction order can change the selected time.
    beam = ParticleRelease(ion(524, 1), [1, 2, 3, 4], [1e16, 1, 1, 2], [0]*4,
                           np.zeros((4, 3)), np.zeros((4, 3)))
    samples = np.zeros((2, 4, 3))
    samples[0, [0, 1, 2], 0] = samples[1, [0, 3], 0] = 1.
    def choose(order):
        return occupancy_trigger(beam, samples[:, order], [1., 2.], particle_ids=beam.particle_id[order],
                                 window_s=(1, 2), in_capture_region=mask)

    first, _, weights = choose([0, 1, 2, 3])
    second, _, permuted = choose([0, 1, 3, 2])
    assert first == second == 1.
    np.testing.assert_array_equal(weights, [1e16 + 2, 1e16 + 2])
    np.testing.assert_array_equal(weights, permuted)


def test_replay_needs_complete_preflight_and_keeps_original_samples():
    from research.rf_ip_mr.run import automatic

    calls, prefix = [], []
    position = np.zeros(3)

    def trace(source, *, quench_s):
        calls.append(quench_s)
        if quench_s is not None:
            position[0] += 1.e-6
        return dict(source=source, occupancy_particle_id=source.particle_id,
                    occupancy_complete=True, occupancy_time_s=[2.],
                    occupancy_position_m=np.ones((1, 2, 3)), prefix=prefix, observations=())

    options = dict(window_s=(0., 2.), in_capture_region=lambda p: p[..., 0] > 0,
                   selections=(), required_prefix_keys=[(11, 1.)],
                   position_atol_m=0., velocity_atol_m_s=0.)
    with pytest.raises(ValueError, match="预飞采样"):
        automatic(release(), trace, **options)
    assert calls == [None]

    calls.clear()
    prefix.append((11, 1., position, np.zeros(3)))
    with pytest.raises(ValueError, match="状态偏差"):
        automatic(release(), trace, **options)
    assert calls == [None, 2.]
    calls.clear()
    with pytest.raises(ValueError, match="出生"):
        automatic(release(), trace, **(options | {"required_prefix_keys": [(23, 1.)]}))
    assert calls == [None]

    def wrong_group(source, *, quench_s):
        return {"source": replace(source, cohort="independent")}

    with pytest.raises(ValueError, match="母群"):
        automatic(release(), wrong_group, **options)


def test_bath_masks_and_random_restart():
    points = [[0.03, 0, 0], [0.13, 0, 0], [0.13, 0, 0.002], [1, 0, 0]]
    labels = region(points, guide_end_m=0.03, hp_end_m=0.13, radius_m=0.002,
                    query_min_m=[0, -0.01, -0.01], query_max_m=[0.2, 0.01, 0.01])
    assert labels.tolist() == ["hp", "lp", "vacuum", "unavailable"]
    random = particle_rng(100, 23, "collision", sample_group="A")
    assert random.random() == 0.6594797819220152
    random.random(5)
    state = random.bit_generator.state
    restored = particle_rng(100, 23, "collision", sample_group="A")
    restored.bit_generator.state = state
    np.testing.assert_array_equal(random.random(7), restored.random(7))
    assert particle_rng(100, 23, "source", sample_group="A").random() != 0.6594797819220152

    def draws(group, batch):
        return {int(i): particle_rng(100, i, "collision", sample_group=group).random() for i in batch}

    original = draws("A", release().particle_id)
    batch = particle_rngs(100, [23, 11], "collision", sample_group="A")
    assert [rng.random() for rng in batch] == [original[23], original[11]]
    assert original == draws("A", [23]) | draws("A", [11])
    assert original[23] != draws("B", [23])[23]
    with pytest.raises(ValueError, match="样本组"):
        particle_rng(100, 23, "collision", sample_group=" ")


def test_pose_and_common_prefix_counterexamples():
    point = [0.005, 0.002, 0.004]
    world = IP_COMPATIBLE_FRAME.position(point)
    np.testing.assert_allclose(world, [-0.004, 0.005, 0.0078], atol=1e-16)
    np.testing.assert_allclose(IP_COMPATIBLE_FRAME.local_position(world), point, atol=1e-16)
    end = ObservationPlane("end", world, normal=IP_COMPATIBLE_FRAME.vector([0, 1, 0]))
    assert check_connection(end, end, position_tolerance_m=0, angular_tolerance_rad=0) == (0, 0)
    offset = np.array([0., -.00201970489258953, .003])
    other = replace(end, center_m=world+offset)
    assert check_connection(end, other, offset_m=offset, position_tolerance_m=1e-15,
                            angular_tolerance_rad=0)[0] < 1e-15
    for wrong in (-offset, [0., 0., .003], [0., -.00201970489258953, 0.]):
        with pytest.raises(ValueError, match="位移"):
            check_connection(end, other, offset_m=wrong, position_tolerance_m=1e-15, angular_tolerance_rad=0)
    tilted = replace(end, normal=(np.sqrt(.75), 0., -.5))
    with pytest.raises(ValueError, match="法向"):
        check_connection(end, tilted, position_tolerance_m=0, angular_tolerance_rad=1.02)
    with pytest.raises(ValueError, match="法向"):
        check_connection(end, replace(end, normal=(0, 0, 1)),
                         position_tolerance_m=0, angular_tolerance_rad=0)
    p = [(11, 1, point, [0, 0, 1])]
    check_prefix(release(), p, p, before_s=2, position_atol_m=0, velocity_atol_m_s=0,
                 required_keys=[(11, 1)])
    with pytest.raises(ValueError, match="预先规定"):
        check_prefix(release(), p, p, before_s=2, position_atol_m=0, velocity_atol_m_s=0,
                     required_keys=[(11, 1), (11, 1.5)])
    with pytest.raises(ValueError, match="状态偏差"):
        check_prefix(release(), p, [(11, 1, point, [0, 0, -1])], before_s=2,
                     position_atol_m=0, velocity_atol_m_s=0, required_keys=[(11, 1)])
    for vector in (0, [np.inf] * 3):
        with pytest.raises(ValueError, match="有限三维"):
            bad = [(11, 1, vector, [0, 0, 1])]
            check_prefix(release(), bad, bad, before_s=2, position_atol_m=0, velocity_atol_m_s=0,
                         required_keys=[(11, 1)])


def test_joint_directed_apertures_and_time_order():
    def crossing(name, clock, x, direction, terminal="domain_exit"):
        return Observation(
            (ObservationPlane.axial(name, 0, radius_m=0.1),), (-1, 1), True,
            [11], [clock], [[x, 0, 0]], [[0, 0, direction]], [0], [direction], [1],
            ("observed", terminal), source=release(),
        )

    selections = ({"plane": "rf_ip", "direction": 1}, {"plane": "ip_mr", "direction": 1})
    upstream = crossing("rf_ip", 3, 0, 1)
    assert ordered_arrivals(release(), [upstream, crossing("ip_mr", 4, 0, 1)], selections) == (1, 1)
    assert ordered_arrivals(release(), [upstream, crossing("ip_mr", 4, 0.2, 1)], selections) == (1, 0)
    assert ordered_arrivals(release(), [upstream, crossing("ip_mr", 4, 0, -1)], selections) == (1, 0)
    with pytest.raises(ValueError, match="反向"):
        ordered_arrivals(release(), [upstream, crossing("ip_mr", 2, 0, 1)], selections)
    with pytest.raises(ValueError, match="完整"):
        ordered_arrivals(release(), [crossing("rf_ip", 3, 0, 1, "data_missing")], selections[:1])
