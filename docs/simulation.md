# 从一次计算到一组对照

先确定指标、样本、固定条件和唯一变化量。只需设计尺寸时直接算几何，只需场时不发射粒子，只改统计时先找已有观测。包内函数适合独立调用；使用 `research/` 的示例需检出匹配版本并从仓根运行。原生调用示意均以已有授权和仓外输入为前提。

## 把第一次计算保存下来

先在仓根安装 `python -m pip install ".[io]"`。进入仓外的新目录，运行 README 中的 OA 代码，再在同一 Python 进程中执行以下两行。目标目录必须尚不存在。

```python
from msdesign.store import write_observations
write_observations("oa_run", source, obs)
```

保留同一工作目录，另开 Python 进程。下例不会启动求场或追踪。

```python
from msdesign.store import read_observations
from msdesign.analysis.beam import transmission

source, obs = read_observations("oa_run")
print(transmission(source, obs))
first = obs.select(plane=obs.planes[0], direction=1, crossing=1)
print(first.particle_id.tolist(), first.tof_s(source)*1e9)
```

应读出 1.0、ID 17 和约 1417.357 ns。换工作目录时传入原目录的绝对路径。保留配对的 `particles.parquet` 与 `events.parquet`，两表分别是一行一个出生粒子和一行一次事件，不要按行号拼接。

## 本次修改需要重新计算吗

| 修改 | 先找哪些已有结果 |
|---|---|
| 换分析窗口、统计量或已存面 | 覆盖充分就重读。未记录的面不能假定没有通过 |
| 换源、出生或追踪精度 | 外加场独立且相符时可继续用，重算受影响的轨迹 |
| 只改同一线性静电边值题的电压 | 核对几何、介质、边界、分组、网格、求场条件和内容代次，再决定能否复用响应 |
| 换几何、装配或原生资产版本 | 重新判断相应场、碰撞几何、轨迹和工作点 |
| 已飞、分析中断 | 先核对原生启动与完成、试次状态、代次及所需文件。若原始数据完整则补提取或分析 |

## 独立部件与联合飞行

以下两题分别给出初态，使用分段均匀的轴向电场。第一题的中段为漂移。第二题把负向返回作为探测事件。

```python
from msdesign.components.orthogonal_accelerator import three_zone
from msdesign.components.single_reflection_tof import reflectron
from msdesign.tracing.axial_exact import trace_axial
from msdesign.particles import particle_release
from msdesign.physics import ion

def beam(z, speed):
    return particle_release(species=ion(100., 1), particle_id=[19], weight=[1.],
        time_s=[0.], position_m=[[0., 0., z]], velocity_m_s=[[0., 0., speed]])

oa = three_zone(edges_m=(0., .005, .01, .02), potentials_v=(100., 70., 70., 0.))
a = oa.trace(beam(.002, 0.), tracer=trace_axial, stop_s=20e-6)
print(a.observation.select(plane="exit_grid", direction=1).velocity_m_s)
mirror = reflectron(drift_m=.1, stages_m=(.08,), potentials_v=(0., 160.))
b = mirror.trace(beam(0., 13891.388135), tracer=trace_axial, stop_s=40e-6)
print(b.observation.select(plane="detector", direction=-1).time_s * 1e6)
```

联合示例使用同一批出生粒子。保留研究目录结构，在含 `research/` 的目录运行 `python -m research.oa_single_reflection_tof.run`，应看到 ID 1、2、3 的负向到达、各自 TOF 和斜率，以及历史冲突点。固定出生时间和速度，仅改变初始 z。这里没有引入 z 与初速的相关性。

## 一处改参

在仓根运行下面的 Python 代码。每次调用从上游值重新构造装配、脉冲和默认出生。省略 `pitch_m` 可只算解析轨迹。投影可用 `max_memory_bytes` 限制分配前的内存估算值。

```python
from research.oa_single_reflection_tof.run import run_case

for grid_v, pitch in [(30., .0005), (70., .0004)]:
    instrument, source, result, projection = run_case(
        potentials_v=(100., 70., grid_v, 0.), pulse_start_s=2e-6,
        drift_m=.1, pitch_m=pitch, stop_s=60e-6, plane=("tof", "detector"))
    print(projection.nodes.size)
```

格距只影响投影。`oa_edges_m`、`oa_placement`、`tof_placement`、`detector_center_m`、`pulse_stop_s` 和实验系 `source` 都可直接传入。导出 STEP 或调用 `run_geometry(..., instrument=instrument)` 时沿用返回的装配。斜率用 `arrival_slope` 的 `delta_z_m` 或 `delta_vz_m_s`，分别得到 s/m 或 s²/m。

这个例子同时展示两种输入的传递。实际做因果对照时固定其中一项。第二中间栅缺少实体，节点投影仅用于几何核对，不得直接用来生成有效场。

## 扫描与迭代

把重复调用写在具体研究中，记录固定条件、变化量、母群和对照。静态 A→B→A 的末次 A 用于看复用；要估计重现性则明确要求独立 A。迭代问题先恢复前置和已完成的观测，让部件评价残差、给出候选，再由计算函数决定补分析、继续还是停止。候选未实际运行时不能填作测量。

**以下两项可能启动 SIMION。** `run`、`seed_iob`、`planes` 和 `face` 是该研究准备好的批次、输入工作台和有效面。请先核对实际程序与路径。

- [静电](../research/static_response/run.py)的 `run_case(run, seed_iob, voltages_v=(40., 80., 40.), planes=planes)` 默认复用末次 40 V。独立复飞须显式给 `fresh_a=True`。
- [RF](../research/rf_drive_scan/run.py)的 `run_case(run, seed_iob, drives=(RFDrive(70., 1.2e6, 0., .07e-6),), exit_plane=face)` 使用 `msdesign.fields.drive.RFDrive`。两入口均可传 `pitch_m`、`source`、`max_step_s`、`duration_s`。对照积分需指定 `compare_reference=True`。

## 离线重放

`OLD_CHECKOUT` 只提供冻结输入，`READONLY_SNAPSHOT.sqlite` 是一致的只读快照。保留仓外路径，避免导入旧包。

```text
python -m research.ip_extraction.run OLD_CHECKOUT READONLY_SNAPSHOT.sqlite
python -m research.rf_ip_mr.run
```

- [IP](../research/ip_extraction/run.py)用 `replay(root, catalog, source_count=10, rf_frequency_hz=4e6, rf_peak_to_peak_v=600., primary_s=.008, rng_seed=19)`。联合离线例可用 `offline_example(window_s=(1e-6, 1e-6), capture_axial_m=(.13, .21))` 改时间窗和局部区间。

IP 示例按种子、粒子 ID 和随机过程恢复缺失的 32 个粒子随机序列，对比整批重算。联合示例以原母群预飞，选定占据时刻后从相同初态正式重放，并核查共同前缀。两例都没有运行真实气体碰撞追踪。
