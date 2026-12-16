# 保存、重读与复用观测

[第一次计算](../README.md) · [验证范围](validation.md) · [设计说明](design.md)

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

## 同一个粒子穿过多次怎么办

从未筛选的完整观测选择实例、面名、方向，必要时指定从 1 开始的穿面序号。只给面名遇到多个实例时，请用 `plane=(实例名, 面名)`。换选择条件从原始结果重新选。取方向时先核对法向。`obs.tof_s(source)` 按 ID 减去各自出生时刻。

加权传输率按满足条件的唯一母粒子计算。原始权重为 1、2、1，只有第一个粒子正向穿过指定面两次，则传输率为 1/4。`transmission` 只回答记录窗口内的到达比例。`final_transmission` 遇到正权重未到达粒子仍在飞行或结局未知时抛出异常。截断、ID 对不上或分母无效要查明原因。碰撞时间、估计入射时间和有效穿面时间应分开解释。

## 本次修改需要重新计算吗

| 修改 | 先找哪些已有结果 |
|---|---|
| 换分析窗口、统计量或已存面 | 覆盖充分就重读。未记录的面不能假定没有通过 |
| 换源、出生或追踪精度 | 外加场独立且相符时可继续用，重算受影响的轨迹 |
| 只改同一线性静电边值题的电压 | 核对几何、介质、边界、分组、网格、求场条件和内容代次，再决定能否复用响应 |
| 换几何、装配或原生资产版本 | 重新判断相应场、碰撞几何、轨迹和工作点。当前版本复用限制见验证页 |
| 已飞、分析中断 | 先核对原生启动与完成、试次状态、代次及所需文件。若原始数据完整则补提取或分析 |

MR 的 P1 摘要可以离线查看。从 P1 推进 P2 时还需要同工况及场代次、已发布的相关试次、完成凭据和完好的原始结果。当前置证据失效时，续算会停在可用前置。先核对报告中的证据，再补提取。P2 默认只测一次。显式联调时，由棱镜部件给建议电压，计算层先恢复已有试次和分析，再在限制内安排下一次候选。

## 从哪里找已有研究

研究脚本需对应 Git 检出，并在独立环境安装读写依赖。离线复算历史棱镜试次需要旧资产目录和一致的只读 SQLite 快照。为活跃索引制作快照时使用 SQLite 的备份接口。

```text
python research/mr_prism_voltage_search/run.py --old-store OLD_ASSET_STORE --catalog-snapshot READONLY_SNAPSHOT.sqlite
python research/comsol_particles/compare.py --help
```

对两份已保存的 MR 观测目录，可在仓根导入 `from research.compact_mr.compare import compare`，调用 `compare(original_dir, compact_dir, scale=0.6)`。先核对场和母群是否相似，再按对应事件次序比较 TOF 比、归一化位置和速度偏差。误差和资格的适用范围见 [验证范围](validation.md)。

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

要输出单个 STEP，先安装 `python -m pip install ".[cad]"`。把下例路径替换为仓外新文件，保留研究目录可导入。

```python
from pathlib import Path
from research.oa_single_reflection_tof.run import demonstration
from msdesign.adapters.cadquery import export_step
instrument, _ = demonstration()
export_step(instrument, Path.home() / "oa_sr_example.step")
```

另开进程重新构造同一设计并读文件，核对真实形状。输出依次为干涉、接触、最小正间隙及对应实体。

```python
from pathlib import Path
from research.oa_single_reflection_tof.run import demonstration
from msdesign.adapters.cadquery import cold_read, geometry_relations
instrument, _ = demonstration()
solids = cold_read(Path.home() / "oa_sr_example.step", instrument)
print(len(solids), geometry_relations(solids, cross_instance_only=False))
```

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

查看输出中的到达时刻和缺失组，见[适用范围](validation.md#单反射与几何)。格距只影响投影。`oa_edges_m`、`oa_placement`、`tof_placement`、`detector_center_m`、`pulse_stop_s` 和实验系 `source` 都可直接传入。导出 STEP 或调用 `run_geometry(..., instrument=instrument)` 时沿用返回的装配。斜率用 `arrival_slope` 的 `delta_z_m` 或 `delta_vz_m_s`，分别得到 s/m 或 s²/m。

其他研究同样从各自的 `run.py` 调用。涉及原生程序的入口可能消耗额度。

- [静电](../research/static_response/run.py)的 `run_case(run, seed_iob, voltages_v=(40., 80., 40.), planes=planes)` 默认复用末次 40 V。独立复飞须显式给 `fresh_a=True`。
- [RF](../research/rf_drive_scan/run.py)的 `run_case(run, seed_iob, drives=(RFDrive(70., 1.2e6, 0., .07e-6),), exit_plane=face)` 使用 `msdesign.fields.drive.RFDrive`。两入口均可传 `pitch_m`、`source`、`max_step_s`、`duration_s`。对照积分需指定 `compare_reference=True`。
- [MR](../research/compact_mr/run.py)用 `point = study(run, base, .6, stop_after="drift_period")`，后续传 `resume=point.ref`。`pitch_m` 是未缩放的六组三轴格距，须与 `field_versions` 的 PA 头相符。`detector_plane` 给出 `surface_id`、`center_m`、`half_widths_m`、`offset_m`，长度同用未缩放米值。另传 `prism_voltages_v`、`step_s` 和 `duration_s`。改 P2 后没有配套条带场就停在已有结果。
- [IP](../research/ip_extraction/run.py)用 `replay(root, catalog, source_count=10, rf_frequency_hz=4e6, rf_peak_to_peak_v=600., primary_s=.008, rng_seed=19)`。联合离线例可用 `offline_example(window_s=(1e-6, 1e-6), capture_axial_m=(.13, .21))` 改时间窗和局部区间。

## 复用前的空间与原件

冻结外部文件后用 `run.bind_snapshot({path: independent_sha256})` 交接。摘要须来自独立凭据。普通可写路径不适用。`msdesign.execution.space_preview({path: peak_bytes}, reserved=reserved, keep_free=minimum)` 按卷合并路径到字节数的映射。所需可用量为新增峰值、未落盘预留及最低留空之和。平板新求解需传 `space_bytes`，`mesh_level` 选网格。

`msdesign.store.assets.preview_copies(root, attempts)` 只查看列出的试次。可传 `cache_bytes`、`added_bytes`、`limit_bytes` 和 `target_bytes` 估计越限后回落到目标的缺口。没有引用及独立恢复证明时保护副本，预览不删除文件。

## 只读复核与批次恢复

在含 `research/` 的目录执行。以下命令使用已有结果，不启动商业程序。平板目录依次是粗网格求解、重开、细网格求解、重开。粒子目录需包含旧释放、采样时刻和探测事件。

```text
python -m research.comsol_particles.plate_evidence COARSE_SOLVE COARSE_READ FINE_SOLVE FINE_READ
python -m research.comsol_particles.compare JAVA_CSV LEGACY_DIR
python -m research.ip_extraction.run OLD_CHECKOUT READONLY_SNAPSHOT.sqlite
python -m research.rf_ip_mr.run
```

IP 示例按种子、粒子 ID 和随机过程恢复缺失的 32 个粒子随机序列，对比整批重算。联合示例以原母群预飞，选定占据时刻后从相同初态正式重放，并核查共同前缀。两例都没有运行真实气体碰撞追踪。

需要实际在另一目录打开平板 MPH 时，主调度者核账并确认空闲后可调用 `python -m research.comsol_particles.run_plate BATCH BIN CACHE VERSION --input-model SOLVED_MPH`。这可能编译 Java 并启动 COMSOL 读取。已有相同记录时可直接复用。切勿把 `--mesh-level` 当作读回参数，它会请求新求解。
