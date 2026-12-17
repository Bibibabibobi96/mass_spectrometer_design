"""双平板静电 A/B/A。调用者提供已授权批次和单实例结构 IOB。"""

from csv import DictReader
from time import perf_counter

import numpy as np

from msdesign.adapters import simion
from msdesign.analysis.beam import transmission
from msdesign.compute.flight import prepare_basis, trace
from msdesign.fields.electric import AxialField
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing import trace_reference

CONVERGENCE_V = 1e-7
DURATION_S = 20e-6
STEP_S = 2e-9
SAMPLE_POINTS_M = ((0.002, 0.002, 0.003), (0.001, 0.003, 0.007))
PLANES = (ObservationPlane("entrance", 0.002), ObservationPlane("exit", 0.008))


def plate_gem(pitch_mm):
    from math import ceil
    nxy, nz = ceil(4/pitch_mm)+1, ceil(11/pitch_mm)+1
    return (f"pa_define({nxy},{nxy},{nz},planar,none,electrostatic,,{pitch_mm},surface=none)\n"
            f"e(1) {{ fill {{ within {{ box3d(0,0,0,4,4,0) }} }} }}\n"
            f"e(2) {{ fill {{ within {{ box3d(0,0,10,4,4,11) }} }} }}\n")


def prepare(run, *, namespace="static-aba", pitch_mm=0.25, executable_identity=None):
    """固定项与单位响应有独立代次；输入改变时返回新代。"""
    gem = plate_gem(pitch_mm)
    binary = executable_identity or run.fingerprint(run.simion)
    fields = []
    for label, voltages in (("fixed", {1: 0.0, 2: 0.0}), ("unit", {1: 1.0, 2: 0.0})):
        fields.append(prepare_basis(gem, voltages, solver=simion, run=run,
                                    convergence=CONVERGENCE_V, namespace=f"{namespace}/plate/{label}",
                                    executable_identity=binary))
    return tuple(fields)


def _samples(path):
    with path.open(newline="") as stream:
        return [{name: float(value) for name, value in row.items()} for row in DictReader(stream)]


def _against_reference(source, observation, path, voltage, duration_s=DURATION_S):
    rows = _samples(path / "field_samples.csv")
    if len(rows) != len(SAMPLE_POINTS_M):
        raise AssertionError("静态场采样数不符")
    xyz_mm = np.array([[row[f"{axis}_mm"] for axis in "xyz"] for row in rows])
    np.testing.assert_allclose(xyz_mm*1e-3, SAMPLE_POINTS_M, atol=1e-14, rtol=0)
    expected_v = voltage*(1-xyz_mm[:, 2]/10)
    actual_v = np.array([row["potential_v"] for row in rows])
    actual_field = np.array([[row[f"e{axis}_v_mm"] for axis in "xyz"] for row in rows])*1000
    expected_field = np.broadcast_to([0, 0, voltage/0.01], actual_field.shape)
    # 单位解的 Refine 收敛电压 1e-7 V，0.25 mm 网格。
    # 线性解析解无物理离散曲率；为多网格残差和梯度除以步长预留误差。
    np.testing.assert_allclose(actual_v, expected_v, atol=2e-3, rtol=0)
    np.testing.assert_allclose(actual_field, expected_field, atol=10.0, rtol=0)
    field = AxialField([0.0, 0.01], [voltage / 0.01])
    timing_errors, velocity_errors = [], []
    for plane in observation.planes:
        obs = observation.select(plane=plane, direction=1)
        expected = trace_reference(source, field=field, plane_z_m=plane.z_m,
                                   direction=1, duration_s=duration_s)
        i, j = obs.event_rows_in_birth_order(), expected.event_rows_in_birth_order()
        observed_time, reference_time = obs.tof_s()[i], expected.tof_s()[j]
        observed_speed, reference_speed = obs.velocity_m_s[i], expected.velocity_m_s[j]
        # 2 ns 步上恒加速线性内插的事件误差上限远低于 1 ns。
        np.testing.assert_allclose(observed_time, reference_time, atol=1e-9, rtol=0)
        np.testing.assert_allclose(observed_speed, reference_speed, atol=5., rtol=0)
        timing_errors.extend(abs(observed_time-reference_time))
        velocity_errors.extend(abs(observed_speed-reference_speed).ravel())
        assert transmission(source, obs) == 1.
    return dict(potential_error_v=float(max(abs(actual_v-expected_v))),
                field_error_v_m=float(np.max(abs(actual_field-expected_field))),
                time_error_s=float(max(timing_errors)), velocity_error_m_s=float(max(velocity_errors)),
                terminal=[str(reason) for reason in observation.terminal_reason])


def run_case(run, seed_iob, *, namespace="static-aba", pitch_m=.00025,
             voltages_v=(40., 80., 40.), source=None, planes=PLANES,
             max_step_s=STEP_S, duration_s=DURATION_S, fresh_a=False,
             compare_grid=False, compare_reference=False):
    """Run only the requested voltages. Independent A and comparisons are opt-in."""
    if not np.isfinite(pitch_m) or pitch_m <= 0:
        raise ValueError("格距须为有限正值")
    voltages = tuple(map(float, voltages_v))
    if not voltages or not np.isfinite(voltages).all():
        raise ValueError("需要有限的电压")
    started = perf_counter()
    binary = run.fingerprint(run.simion)
    fixed, unit = prepare(run, namespace=namespace, pitch_mm=pitch_m*1000, executable_identity=binary)
    basis_elapsed = perf_counter()-started
    if source is None:
        source = ParticleRelease(species=ion(100., 1), particle_id=[17, 83],
                                  weight=[1., 3.], time_s=[0.35e-6, 0.65e-6],
                                  position_m=[[.002, .002, .001], [.001, .003, .0015]],
                                  velocity_m_s=[[0., 0., 1000.], [0., 0., 1100.]])
    programs = simion.programs()
    deps = simion.native_inputs(seed_iob, fixed, static_terms=((unit, 1.),), identify=run.fingerprint)
    results, references = [], {}
    scan_voltages = voltages + (voltages[:1] if fresh_a else ())
    for i, voltage in enumerate(scan_voltages):
        current = perf_counter()
        work, observation = trace(source, run=run, tracer=simion, planes=planes,
            namespace=namespace, fresh=i == len(voltages),
            upstream=f"{fixed.parent.name},{unit.parent.name}", seed_iob=seed_iob,
            carrier_pa=fixed, duration_s=duration_s, static_terms=((unit, voltage),),
            max_step_s=max_step_s, probes_m=SAMPLE_POINTS_M if compare_reference else (),
            dependencies=deps, executable_identity=binary, program_ids=programs)
        results.append((work, observation, perf_counter()-current))
        if compare_reference and work not in references:
            references[work] = _against_reference(source, observation, work, voltage, duration_s)
    changed = prepare(run, namespace=namespace, pitch_mm=pitch_m*500, executable_identity=binary) if compare_grid else None
    return dict(work=[str(row[0]) for row in results], wall_s=[row[2] for row in results],
                source=source, voltages_v=scan_voltages, observations=[row[1] for row in results],
                basis_prepare_wall_s=basis_elapsed, basis=[str(fixed), str(unit)],
                grid_check=list(map(str, changed)) if changed else None,
                reference=[references[row[0]] for row in results] if compare_reference else None)
