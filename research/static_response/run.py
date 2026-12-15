"""双平板静电 A/B/A。调用者提供已授权批次和单实例结构 IOB。"""

from csv import DictReader
from pathlib import Path
from time import perf_counter

import numpy as np

from msdesign.adapters import simion
from msdesign.analysis.beam import transmission
from msdesign.compute.flight import prepare_basis, trace
from msdesign.fields.electric import AxialField
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import particle_release
from msdesign.physics import ion
from msdesign.tracing import trace_reference

CONVERGENCE_V = 1e-7
DURATION_S = 20e-6
STEP_S = 2e-9
SAMPLE_POINTS_M = ((0.002, 0.002, 0.003), (0.001, 0.003, 0.007))
PLANES = (ObservationPlane("entrance", 0.002), ObservationPlane("exit", 0.008))


def plate_gem(pitch_mm):
    nxy, nz = round(4/pitch_mm)+1, round(11/pitch_mm)+1
    return (f"pa_define({nxy},{nxy},{nz},planar,none,electrostatic,,{pitch_mm},surface=none)\n"
            f"e(1) {{ fill {{ within {{ box3d(0,0,0,4,4,0) }} }} }}\n"
            f"e(2) {{ fill {{ within {{ box3d(0,0,10,4,4,11) }} }} }}\n")


def prepare(run, *, namespace="static-aba", pitch_mm=0.25):
    """固定项与单位响应有独立代次；输入改变时返回新代。"""
    gem = plate_gem(pitch_mm)
    fields = []
    for label, voltages in (("fixed", {1: 0.0, 2: 0.0}), ("unit", {1: 1.0, 2: 0.0})):
        fields.append(prepare_basis(gem, voltages, solver=simion, run=run,
                                    convergence=CONVERGENCE_V, namespace=f"{namespace}/plate/{label}"))
    return tuple(fields)


def _samples(path):
    with path.open(newline="") as stream:
        return [{name: float(value) for name, value in row.items()} for row in DictReader(stream)]


def _against_reference(source, observation, path, voltage):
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
    for plane in PLANES:
        obs = observation.select(plane=plane, direction=1)
        expected = trace_reference(source, field=field, plane_z_m=plane.z_m,
                                   direction=1, duration_s=DURATION_S)
        np.testing.assert_array_equal(obs.particle_id, expected.particle_id)
        # 2 ns 步上恒加速线性内插的事件误差上限远低于 1 ns。
        np.testing.assert_allclose(obs.tof_s(source), expected.tof_s(source), atol=1e-9, rtol=0)
        np.testing.assert_allclose(obs.velocity_m_s, expected.velocity_m_s, atol=5., rtol=0)
        timing_errors.extend(abs(obs.tof_s(source)-expected.tof_s(source)))
        velocity_errors.extend(abs(obs.velocity_m_s-expected.velocity_m_s).ravel())
        assert transmission(source, obs) == 1.
    return dict(potential_error_v=float(max(abs(actual_v-expected_v))),
                field_error_v_m=float(np.max(abs(actual_field-expected_field))),
                time_error_s=float(max(timing_errors)), velocity_error_m_s=float(max(velocity_errors)),
                terminal=[str(reason) for reason in observation.terminal_reason])


def run_case(run, seed_iob, *, namespace="static-aba", compare_grid=True):
    started = perf_counter()
    fixed, unit = prepare(run, namespace=namespace)
    basis_elapsed = perf_counter()-started
    source = particle_release(species=ion(100., 1), particle_id=[17, 83],
                              weight=[1., 3.], time_s=[0.35e-6, 0.65e-6],
                              position_m=[[.002, .002, .001], [.001, .003, .0015]],
                              velocity_m_s=[[0., 0., 1000.], [0., 0., 1100.]])
    results = []
    for label, voltage, independent in (("A", 40., False), ("B", 80., False),
                                        ("A", 40., False), ("A", 40., True)):
        info = dict(seed_iob=seed_iob, carrier_pa=fixed, source=source,
                    duration_s=DURATION_S, static_terms=((unit, voltage),),
                    max_step_s=STEP_S, probes_m=SAMPLE_POINTS_M, quality=8)
        def materialize(work):
            return simion.flight_command(run.simion, work, **info)
        key = simion.flight_key(run.simion, planes=PLANES, **info)
        tag = f"{label}-independent" if independent else label
        case = f"{namespace}/{tag}/{key}"
        current = perf_counter()
        work, observation = trace(source, run=run, key=case, prepare=materialize,
                                  tracer=simion, planes=PLANES,
                                  upstream=f"{fixed.parent.name},{unit.parent.name}")
        elapsed = perf_counter()-current
        results.append((Path(work), observation, voltage, elapsed))
    a, b, reused, repeated = results
    assert a[0] == reused[0] and len({a[0], b[0], repeated[0]}) == 3
    assert (a[0] / "trajectory.csv").read_bytes() == (repeated[0] / "trajectory.csv").read_bytes()
    assert (a[0] / "field_samples.csv").read_bytes() == (repeated[0] / "field_samples.csv").read_bytes()
    if any(path.suffix.startswith(".pa") for work in {a[0], b[0], repeated[0]} for path in work.iterdir()):
        raise AssertionError("静态飞行写出候选 PA")
    reference = [_against_reference(source, observation, work, voltage)
                 for work, observation, voltage, _ in results]
    changed = prepare(run, namespace=namespace, pitch_mm=0.125) if compare_grid else None
    if changed:
        assert set(changed).isdisjoint((fixed, unit))
    return dict(work=[str(row[0]) for row in results], wall_s=[row[3] for row in results],
                basis_prepare_wall_s=basis_elapsed, basis=[str(fixed), str(unit)],
                grid_check=list(map(str, changed)) if changed else None,
                candidate_pa_files=0, reference=reference)

