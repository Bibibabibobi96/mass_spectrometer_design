# COMSOL Java Batch

按任务从 `batch`、`geometry`、`plate`、`particle_tracing` 或 `terminal` 导入对应入口。只读已保存的几何 JSON 或历史表格无需商业程序。打开 MPH 即使没有求解也可能启动 COMSOL，先核对授权与动作。

| 要做的事 | 进入 |
|---|---|
| 查路径、Java 字节码、版本或编译缓存 | [编译与批处理](batch.py)中的 `compiled_class` |
| 调整几何、选择、网格、求场、保存或重开模型 | [建模和解](modeling.md) |
| 按已解析驱动离线准备电势与切换时间 | [voltage_settings](voltages.py) |
| 设置粒子终态记录、提取已有解、核对身份与壁面、定位停滞 | [粒子与结果](particle_tracing.md) |

多路电势按实际节点标签一一绑定，以 `epoch_s` 表示模型零时刻对应的实验秒。`parameters` 和 `variables` 用无量纲 SI 数值，`potentials` 恢复 V，`events_s` 给模型时钟上的边沿。按求解区间选取事件，初始状态单独核对。解析分支不隐式平滑，实测表尚不转换。此接口只生成离线设置，未写入 MPH。原生验收还须打开实际模型，逐项核对参数、函数或变量、边界、事件与平滑、实际引用的场解，分开核内部步长、事件与输出采样。

Python 负责组织与读取，Java 负责模型 API。`compiled_class(scope, bin_dir, version, source_name)` 按源码、编译器和版本匹配已发布的编译试次，源码和字节码共同封存。没有独立可写的编译缓存。独立编译只传 `run.scope("compile")`。`run_geometry`、`sample_plate` 和 `extract_particles` 需要调用方传入 `run.scope(kind, compile_first=True)`，新建几何取 `prepare`，平板求解取 `solve`，重开或提取取 `read`。动作不符在编译前拒绝。单独生成编译请求时传 `identify=run.inputs.identify`，生成重开命令时传 `inputs=run.inputs`。旧 LiveLink 调用和服务器配置不属于本包的启动条件。

[批处理入口](batch.py)按 Java 类和动作确定试次类型与完整产物，启动前核对实际写入的 `operation`。`PlateRun` 只负责平板，`GeometryRun` 只负责建域和几何读回。同为 `particle-read`，`ParticleRun` 提取样本和摘要，`TerminalRun` 提取终态。只按主进程日志计求解启动次数，核对完成次序和该入口支持的重开标记。批处理日志用于独立核查，转发的同一启动不能重复计数。

路径、编译、许可证、模型求解和提取错误分别处理。日志里定位第一处失败的 feature、选择和实际解，不要靠更换工作目录、重复启动或增加网格密度掩盖问题。
