# COMSOL Java Batch

按任务从 `batch`、`geometry`、`plate`、`drive`、`drive_cell`、`particle_tracing` 或 `terminal` 导入对应入口。只读已保存的几何 JSON 或历史表格无需商业程序。打开 MPH 即使没有求解也可能启动 COMSOL，先核对授权与动作。

| 要做的事 | 进入 |
|---|---|
| 查路径、Java 字节码、版本或编译缓存 | [编译与批处理](batch.py)中的 `compiled_class` |
| 调整几何、选择、网格、求场、保存或重开模型 | [建模和解](modeling.md) |
| 求解已安装实体的驱动、场和运动，逐体核对接触 | [已安装实体的瞬态驱动](#已安装实体的瞬态驱动) |
| 绑定电极、采样、求解或重开瞬态参考间隙 | [多路电压和瞬态参考间隙](#多路电压和瞬态参考间隙) |
| 设置粒子终态记录、提取已有解、核对身份与壁面、定位停滞 | [粒子与结果](particle_tracing.md) |

Python 负责组织与读取，Java 负责模型 API。`compiled_class(scope, bin_dir, version, source_name)` 按源码、编译器和版本匹配已发布的编译试次，源码和字节码共同封存。没有独立可写的编译缓存。独立编译只传 `run.scope("compile")`。`run_geometry`、`sample_plate` 和 `extract_particles` 需要调用方传入 `run.scope(kind, compile_first=True)`，新建几何取 `prepare`，平板求解取 `solve`，重开或提取取 `read`。动作不符在编译前拒绝。单独生成编译请求时传 `identify=run.inputs.identify`，生成重开命令时传 `inputs=run.inputs`。旧 LiveLink 调用和服务器配置不属于本包的启动条件。

[批处理入口](batch.py)按 Java 类和动作确定试次类型与完整产物，启动前核对实际写入的 `operation`。`PlateRun` 只负责静态平板，`GeometryRun` 只负责建域和几何读回。同为 `particle-read`，`ParticleRun` 提取样本和摘要，`TerminalRun` 提取终态。只按主进程日志计求解启动次数，核对完成次序和该入口支持的重开标记。批处理日志用于独立核查，转发的同一启动不能重复计数。

路径、编译、许可证、模型求解和提取错误分别处理。日志里定位第一处失败的 feature、选择和实际解，不要靠更换工作目录、重复启动或增加网格密度掩盖问题。

## 已安装实体的瞬态驱动

从 [drive](drive.py) 调用。输入只取已建的原生几何、同一份安装后 `ElectrodeSet`、`DriveTable` 和原出生母群。不传部件或装配对象，不按仪器名称分支。平行参考间隙与实体共用电压、时间步、场力耦合和求解器设置。

```python
work, result = solve_electrodes(
    run.scope("solve", compile_first=True), bin_dir, version, geometry_work,
    electrodes, drives, source, bounds_m=(lower, upper), mesh_level=level,
    probes_m=points, times_s=output_times, max_step_s=step,
)
```

- `geometry_work` 取 `run_geometry` 建模试次。核对定义及实体顺序。在副本上用真空盒减实体。只支持一个连通真空域、不共享边界面的具名电极、六个绝缘外表面，不接理想透明网。边界与网格级别 1 到 9 显式指定。探针给域内三维坐标，测电势可放在电极面上。
- 原生面编号随布尔操作变化。取差集后的每个实体选择，按安装实例和电势组合并到 Electric Potential，按安装实例和实体分别建 Freeze 壁。外壁另列。实体没有边界面、重复认领同一面、选择错误或状态证据缺失均拒绝。冻结只说明接触或出域，吸收另需科学依据。
- 一次只接收一个非空、同物种、非零整数电荷态的独立母群。模型零时刻对应最早出生。按精确出生时间稳定排序，同刻共用一个 [Release from Data File](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_math.06.27.html)，逐行内嵌位置和速度。各节点的 `rt` 均显式设置并加入输出时间表。出生须早于观察终点，时钟不可区分时拒绝，不量化或合并不同出生。`times_s` 给从零递增的相对秒。返回 `time_s` 为含边沿短步的实验秒，`potential_v`、`field_v_m` 按时刻和探针排列，矢量末轴为 xyz。`tracks` 保持原 ID 和出生顺序，可直接做公共穿面分析。用 `cpt.st` 和壁面记录截断冻结尾段，`cpt.fs` 在早期输出帧也可能是最终状态。
- 核对各释放节点、粒子属性、储存粒子状态和禁止编号复用。对照 [`cpt.rti`](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/ParticleTracingModuleUsersGuide.pdf#page=44)、`cpt.pidx`、实际质量、电荷与出生状态，按原 ID 还原。出生前空帧不算运动，出生后缺测或编号冲突即拒绝。分时路径已核对离线输入和读回，原生释放顺序、时刻与运动待验。每个不同出生时刻增加一个节点，长连续流先评估节点数和输出规模。独立的双帧终态提取仍只接受同刻母群。
- 依赖原生电离时逐项核对 [Ionization](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.09.html) 的初级、次级电子与离子生成选项，以及[次级容量和实际释放](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_math.06.02.html)。当前实体驱动入口不启动原生电离、混合物种反馈或自洽求解。
- `electrode_result(work, source)` 离线读数。`read_electrodes(run.scope("read", compile_first=True), bin_dir, version, work, source)` 另开已求解 MPH 副本，复查设置与结果，不重算。求解和重开都返回工作目录和 `ElectrodeResult`。

## 多路电压和瞬态参考间隙

[voltage_settings](voltages.py) 按实际节点标签一一绑定已解析的 `DriveTable`。`epoch_s` 是模型零时刻对应的实验秒。`parameters` 和 `variables` 用无量纲 SI 数值，`ms_t` 恢复实验时钟，`potentials` 恢复 V。边沿 `events_s` 和采样横坐标按模型秒给出，比较开关时刻直接用模型时钟，避免加回大时间偏移时跨过边沿。

采样点写入 Global Definitions 的[内嵌插值表](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_definitions.21.067.html)，不重采样。线性直接查表。保持前值由 Variables 的 `if` 选已到达的节点，禁用最近邻替代。周期、末点、区间外置零、比例和参考电压在表达式中落实。拒绝外推时按实验秒传 `window_s`，有效段缺覆盖在启动前拒绝。表的常数外延不能作为允许外推的依据。

[solve_cell](drive_cell.py) 用 `run.scope("solve", compile_first=True)`，依次传安装目录、版本、沿 z 排列的组、驱动表、单个参考离子，显式给 `width_m`、`gap_m`、从零递增的相对 `times_s` 和 `max_step_s`。只用于平行真空间隙，离子须在同一间隙内完成观测。重开用 `read_cell(run.scope("read", compile_first=True), bin_dir, version, work)` 读取副本，不重算。两者都返回工作目录和 `(t, field, track)`。按 SI 读取局部秒、四行 V/Ex/Ey/Ez 和六行 xyz/vxyz。场的末轴交替排列极面中心和间隙中点，比较场取中点，内极面两侧场可不同。

[DriveRun](DriveRun.java) 在一个研究中先求时变电场，再追踪。核对每组 Electric Potential 的选择和 V0、粒子释放与物种、[Electric Force](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.22.html) 三分量引用的 `sol2` 同时刻场、粒子解 `sol1`。

核对[时间求解器](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_solver.51.51.html)先看 `odesolvertype`。场用隐式 `timemethod` 的一阶 BDF 手动步并保存实际步。粒子用显式 `timemethodexp` 的严格 DOPRI5 与步长上限。时间网格加入边沿及两侧短步，核对两套实际时刻和数组。曾在联立求解时看到 100 V 脉冲过冲到 142.1875 V。改变初始化、步进或插值后，须复查开关前后和平台内的电压、场与冲量。
