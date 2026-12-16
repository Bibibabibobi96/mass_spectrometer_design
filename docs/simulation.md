# 从一次计算到一组对照

先确定指标、样本、固定条件和变化量。只需设计尺寸时直接算几何，只需场时不发射粒子，只改统计时先找已有观测。使用 `research/` 的示例需检出匹配版本并从仓根运行。原生调用示意均以已有授权和仓外输入为前提。

## 怎样划分一次计算

按要回答的问题划分。给定输入求一份场、追踪一批粒子、从观测算一个指标都可以是一次计算。评价一套设计也可作为一次计算，内部按需组合上述步骤。一次请求可能直接取得已有结果，也可能需要多次实际启动。核算资源消耗时只看实际启动的证据，不能用请求数代替。

涉及粒子运动时，按下列方式组织研究。后文的示例各自只覆盖其中一部分。

| 研究 | 怎样计算 |
|---|---|
| 独立部件 | 给出该问题的初始条件，在部件模型内研究运动和局部指标 |
| 多部件连续模拟 | 从原始出生开始，在同一实验时钟下连续传播。部件边界可记录事件，保留粒子 ID、权重和原母群。当前设计不采用逐段交接、重新释放粒子的流程 |
| 预飞后控制重放 | 先预飞，从观测决定控制时刻或策略。正式计算从同一批原始出生重新开始，在指定时刻施加控制。预飞提供决策依据，正式计算覆盖完整运动过程 |

## 单次计算的输入与输出

先说清这一项计算要交付什么结果，再按物理意义选取真正影响它的输入。研究可以把条件放在一起管理，每一步只取所需部分。下面六组帮助判断哪些条件会一起变化，无需为每组建立一个类，也无需每次填齐六组。

| 条件 | 需要回答的问题 |
|---|---|
| 物理设计 | 用哪个部件或装配，形状、位置和电极分组是什么 |
| 工作条件 | 施加哪些电压、频率、相位和时序，处于什么气体环境 |
| 粒子来源 | 哪批粒子，物种、出生时刻、位置、速度和权重是什么 |
| 计算条件 | 采用哪个物理模型、求解方法、网格、步长和精度 |
| 观测要求 | 在哪里、何时、记录哪些事件或状态 |
| 分析要求 | 选哪个样本范围、统计窗口和指标 |

例如，RF 扫描中求一份基础响应只需相应几何、边界与求场条件。每组驱动结合可用响应、原始母群和追踪条件得到运动结果，出口事件可在追踪时记录。求窗口传输率时只需配对的母群、有效观测和统计条件。解析场可直接使用，单独统计也无需先保存完整轨迹。

判断复用范围时看改变的条件实际影响了哪项结果。只筛选已有记录、改变原生记录内容、让粒子到达时停止，分别影响分析、可用记录和运动过程。不能只凭它们都涉及同一个面就按同一种变更处理。

### 记录内容与长期保留范围

**记录分工。** 计算本身提供解释结果所需的基础信息。部件定义专业观测及其物理含义，跨部件条件由装配定义，研究按问题选择并组合。额外诊断按需开启。若某项诊断直接支撑本次结论，就属于该结论的必要证据。

**日常粒子研究默认保留关键事件的可复用状态（P2）。** 先保证能复核本次结论，再考虑不重新追踪还能做哪些分析。例如，已选定的 RF 出口若要支持后续束流分析，应能按粒子身份找回过面时刻、位置、速度及相应的出生条件。保留关键事件不要求保存全部积分步。

| 研究需要 | 保留范围 |
|---|---|
| 只需复核当前结论（P1） | 大规模初筛等场景经确认可精简到支撑该结论的证据，说明放弃了哪些后续分析 |
| 还要考察部分运动过程（P3） | 在关键事件之外，保留指定粒子、区域或时段的状态，例如控制重放所需的共同采样 |
| 还要广泛重查运动过程（P4） | 综合重算代价和未来用途，明确选择保留完整运动记录。能补提取哪些事件仍取决于实际覆盖和精度 |

以上范围用于说明研究取舍，无需建立固定的软件等级。具体事件、字段、采样范围和偏离日常默认的条件，以相应研究或专业说明中已确认的约定为准。未明确的取舍不能由 Agent 自行定为长期默认，也不能把单次实验的选择推广到其他研究。

### 怎样理解缺少的结果

计算加权传输率时，只有分母有效、窗口记录完整且通过的总权重为零，才能报告该窗口传输率为零。未记录目标面时先看留存轨迹能否补提取。记录损坏或覆盖不足时指出证据缺口。计算失败、正常算完但没有有效候选、测得的指标未达目标，分别说明原因。

例如 100 个等权离子在完整观测窗内有 80 个通过，15 个在通过前损失，另 5 个未通过且仍在飞行。窗口传输率为 80%，最终传输率尚未确定。现有[传输率计算](../src/msdesign/analysis/beam.py)中 `transmission` 返回窗口比例，`final_transmission` 对这种未决情况报错。观测覆盖不足时，两者都不能报零。

### 结果如何保存和读取

分别决定记录什么、哪些内容需要长期保存、这次要读入什么。返回给调用者的科学含义保持一致，底层数据根据访问方式选择。以下是设计原则，实际能否局部读取取决于格式和现有实现。

| 数据与用途 | 处理方式 |
|---|---|
| 数值、解析公式、小型数组或观测表 | 直接在内存使用。需要跨进程复用时再保存必要内容 |
| 大型轨迹或网格 | 保留能定位到确定版本及来源的引用。支持局部访问时按粒子、时间窗、列或区域读取。选择依据是用途、读取代价和可用内存，不设统一的文件大小分界 |
| SIMION PA、COMSOL MPH 等原生资产 | 使用受管理的资产引用，由相应适配器解释格式。路径本身不足以证明内容身份。科学计算无需自己解析厂商文件 |

只读摘要时不加载无关原件。例如读取 MR 漂移周期无需打开下游的场文件。复用已确认的不可变资产时沿用已有身份，避免重复复制和全文哈希。如果查询需要全量加载或启动商业软件，先说明成本和限制，再由调用方显式选择。读取已有结果不隐式补算，缺少证据时指出缺项。

## 把第一次计算保存下来

先在仓根安装 `python -m pip install ".[io]"`。进入仓外的新目录，运行 README 中的 OA 代码，再在同一 Python 进程中执行以下两行。目标目录必须尚不存在。

```python
from msdesign.store import write_observations
write_observations("oa_run", source, obs)
```

## 重读已有观测

已安装 `io` 可选依赖且已有观测目录时，可直接在新进程运行下例，无需求场或追踪。`oa_run` 是首页示例的保存目录，读取其他结果时换成实际目录的路径。目录中需要配对的 `particles.parquet` 与 `events.parquet`，分别是一行一个出生粒子和一行一次事件，不要按行号拼接。

```python
from msdesign.store import read_observations
from msdesign.analysis.beam import transmission

source, obs = read_observations("oa_run")
print(transmission(source, obs))
first = obs.select(plane=obs.planes[0], direction=1, crossing=1)
print(first.particle_id.tolist(), first.tof_s(source)*1e9)
```

首页示例应读出 1.0、ID 17 和约 1417.357 ns。例中取第一个面的首次正向事件，分析其他实验时按实际实例、面名、方向和穿面次序选择。

## 本次修改需要重新计算吗

| 修改 | 先找哪些已有结果 |
|---|---|
| 换分析窗口、统计量或已存面 | 覆盖充分就重读。未记录的面不能假定没有通过 |
| 换源、出生或追踪精度 | 外加场独立且相符时可继续用，重算受影响的轨迹 |
| 只改同一线性静电边值题的电压 | 核对几何、介质、边界、分组、网格、求场条件和内容代次，再决定能否复用响应 |
| 换几何、装配或原生资产版本 | 重新判断相应场、碰撞几何、轨迹和工作点 |
| 已飞、分析中断 | 先核对原生启动与完成、试次状态、代次及所需文件。若原始数据完整则补提取或分析 |

复用取决于物理和数学上的独立性。改下游 MR 电压时，即使能复用电极响应，也要考虑场对上游的影响，通常需从原出生重算连续轨迹。仅换触发选择算法且已有观测覆盖充分，可以重用预飞，再判断正式控制是否改变。改变了预飞期间的驱动、出生或碰撞条件时，需取得新条件下的预飞结果。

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

## 同时调整 OA 电压与投影格距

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

## 参数扫描、迭代与组合优化

研究决定尝试哪些条件以及怎样比较。每个候选沿用单次计算，按实际需要复用其中的步骤。

- **参数扫描**写清逐项配对还是遍历所有组合。两档电压和两档频率，配对得到两组，全组合得到四组。静态 A→B→A 的末次 A 用于看复用。估计重现性则明确要求独立 A。
- **迭代优化**用已完成的结果选择下一候选。以局部调谐为例，先恢复前置和已有观测，由部件评价残差、给出建议，再由计算函数按研究设定决定补分析、继续还是停止。未经测量的建议不能填作测量值。
- **组合优化**可以同时选择部件结构、装配和工况。每个候选可包含预飞、控制重放和多组对照，也可能只需从已有观测重算指标。

### 静电与 RF 扫描示例

**以下两项可能启动 SIMION。** `run`、`seed_iob`、`planes` 和 `face` 是该研究准备好的批次、输入工作台和有效面。请先核对实际程序与路径。

- [静电](../research/static_response/run.py)的 `run_case(run, seed_iob, voltages_v=(40., 80., 40.), planes=planes)` 默认复用末次 40 V。独立复飞须显式给 `fresh_a=True`。
- [RF](../research/rf_drive_scan/run.py)的 `run_case(run, seed_iob, drives=(RFDrive(70., 1.2e6, 0., .07e-6),), exit_plane=face)` 使用 `msdesign.fields.drive.RFDrive`。两入口均可传 `pitch_m`、`source`、`max_step_s`、`duration_s`。对照积分需指定 `compare_reference=True`。

## IP 历史回放与联合控制重放

以下两例独立运行，都没有运行真实气体碰撞追踪。只看预飞和控制重放时直接运行联合示例。

### 恢复 IP 抽样

`OLD_CHECKOUT` 只提供冻结输入，`READONLY_SNAPSHOT.sqlite` 是一致的只读快照。保留仓外路径，避免导入旧包。

```text
python -m research.ip_extraction.run OLD_CHECKOUT READONLY_SNAPSHOT.sqlite
```

[IP 示例](../research/ip_extraction/run.py)按种子、粒子 ID 和随机过程恢复抽样序列，与整批重算对比。原工况留出第 18 至 49 个粒子，共 32 个。改参示例 `replay(root, catalog, source_count=10, rf_frequency_hz=4e6, rf_peak_to_peak_v=600., primary_s=.008, rng_seed=19)` 只有 10 个粒子，不覆盖缺批恢复。

### RF → IP → MR 联合离线示例

```text
python -m research.rf_ip_mr.run
```

[联合示例](../research/rf_ip_mr/run.py)用预设位置和时刻演示如何选择触发时刻、从同一母群重放并核对触发前的采样。示例没有计算 RF、IP 或 MR 中的真实轨迹。可用 `offline_example(window_s=(1e-6, 1e-6), capture_axial_m=(.13, .21))` 改时间窗和局部区间。
