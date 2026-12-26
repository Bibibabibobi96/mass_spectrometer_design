# COMSOL Java Batch

离线交付用 [write_inputs](delivery.py) 向核实过的 STEP 包添加电势组、变量、参数与必要的插值表。透明栅另列位置和尺寸。仅在可直接投影时提供独立的 `java/` 目录，避免构造程序的输出覆盖 STEP 的 `geometry.json`。原生批处理和离线构造共用属性文件写法。导入后仍须确定选择、边界及时间设置，未经验证不能声称已有 MPH 或有效场解。

按任务从 `batch`、`geometry`、`plate`、`drive`、`drive_cell`、`coupled`、`particle_tracing` 或 `terminal` 导入对应入口。只读已保存的几何 JSON 或历史表格无需商业程序。打开 MPH 即使没有求解也可能启动 COMSOL，先核对授权与动作。

| 要做的事 | 进入 |
|---|---|
| 查路径、Java 字节码、版本或编译缓存 | [编译与批处理](batch.py)中的 `compiled_class` |
| 绕组、永磁环和线性磁极的静磁场 | [轴对称静磁场](#轴对称静磁场) |
| 调整几何、选择、网格、求场、保存或重开模型 | [建模和解](modeling.md) |
| 求解已安装实体的驱动、场和运动，逐体核对接触 | [已安装实体的瞬态驱动](#已安装实体的瞬态驱动) |
| 绑定电极、采样、求解或重开瞬态参考间隙 | [多路电压和瞬态参考间隙](#多路电压和瞬态参考间隙) |
| 在已建立的热发射与静电双向耦合模型中求解或重读 | [热发射耦合](#热发射耦合) |
| 设置粒子终态记录、提取已有解、核对身份与壁面、定位停滞 | [粒子与结果](particle_tracing.md) |

Python 负责组织与读取，Java 负责模型 API。`compiled_class(scope, bin_dir, version, source_name)` 按源码、编译器和版本匹配已发布的编译试次，源码和字节码共同封存。没有独立可写的编译缓存。独立编译只传 `run.scope("compile")`。`run_geometry`、`sample_plate` 和 `extract_particles` 需要调用方传入 `run.scope(kind, compile_first=True)`，新建几何取 `prepare`，平板求解取 `solve`，重开或提取取 `read`。动作不符在编译前拒绝。单独生成编译请求时传 `identify=run.inputs.identify`，生成重开命令时传 `inputs=run.inputs`。旧 LiveLink 调用和服务器配置不属于本包的启动条件。

[批处理入口](batch.py)按 Java 类与设置中的 `operation` 确定试次类型与完整产物。动作、输入模型、属性文件和读回共用本次设置。准备时和接收产物前分别核对落盘的全部属性及输入模型来源。原生完成凭据与这两次检查各自独立。`PlateRun` 只负责静态平板，`GeometryRun` 只负责建域和几何读回。同为 `particle-read`，`ParticleRun` 提取样本和摘要，`TerminalRun` 提取终态。只按主进程日志计求解启动次数，按动作核对加载、启动、指定模型保存、完成的顺序及次数。加载原有模型再求解时，先清掉旧的结果表数据和缓存图。结果表不得兼作该入口的原始输入。不得把模板附带的旧表当作本次实测值。批处理日志用于独立核查，转发的同一启动不能重复计数。

每个 Java 入口独占一次批处理进程。建模或求解时只显式保存该动作要求的模型，只读时不保存。加载、求解启动与完成凭据必须按实际动作依次出现，加载耗时须为非负整数纳秒。使用 [`-nosave`](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_running.38.31.html) 避免退出时再次保存。6.4 实测显式移除模型时曾发生进程崩溃，交由进程退出释放。这消除了多余的清理调用，厂商内部崩溃原因未明。已有文件但无完成凭据时保留失败记录，独立重开只能证明已保存解的可读性与读回内容。

当前加载 MPH 的动作按 v3 方法登记输入版本和实际加载方式，旧试次缺少该证据，不能自动命中。已确认的历史原件仍可作为明确输入重新读取。

**加载模型。** 先用已有提取。补提取、在已存场上独立追踪、重新求解和交付分别核对所需几何、网格、选择、场解和粒子条件。`loadCopy` 只说明加载方式。各 Java 入口共用[批次请求](batch.py)的一次选择，`input_identity` 绑定来源，`input_path` 明列直接读取的绝对路径，无此项则使用本次独立的 `input.mph`。不得沿用上次路径设置。

本机 6.4.0.293 只对核实同代设置、无外部文件项、无相邻模型锁的受管生产物开放受保护加载，路径须能用 ASCII 表达。派生模型还需生产时直接加载的依据。其他情况独立复制，外部依赖仍须逐项核对。加载、修改和保存分开，原件禁止原地编辑。直读省去输入副本，仍估算模型暂存与求解峰值。

路径、编译、许可证、模型求解和提取错误分别处理。日志里定位第一处失败的 feature、选择和实际解，不要靠更换工作目录、重复启动或增加网格密度掩盖问题。

**核心与隔离。** `run.scope(..., cores=n)` 给后续模型批处理指定 `-np`，默认两核。核对日志中的实际核心报告。每试次独立临时、配置、数据、恢复和偏好目录，关闭自动保存，不接管已有会话。准备并发实体请求时可将已登记的编译产物和受限输入组成 `drive.DriveInputs(run.inputs, bytecode, cores)` 替代提交通道，此时只构造请求。由主控安排，调用方按实际试次读结果。

`-inputfile` 只指向本试次的独立字节码副本。即使只读 MPH 且带 `-nosave`，COMSOL 也可能在输入旁写 `.class.status`。直接引用编译原件会让后续任务改写同一路径。副本按实际大小计入工作区，受管副本绑定编译来源。状态文件存在时随日志原样保留，单独核对。本机 6.4 曾在退出码为零、加载和完成顺序正确且读回逐项一致时写出 `Error`，原因待查。遇到冲突保留双方证据，检查内部错误、启动计数和交付，禁止据此自动重试或推断求解成功。

**受限参数扫描。** 同网格线性平板可在 `sample_plate` 显式给 `left_sweep_v`，包含至少两个不同值，首项为原左板电压。一次原生求解含多个有序延续点，点数不算独立重复。打开 Stationary Solver 下的 Parametric 节点查看参数、顺序和单位。按原生命令日志核对实际步数，再核对解参数和每点四个量的三处探针。重开时显式带原序列。不可将延续点当作相互独立的初值对照，不能用最终一行代替整批。

## 已安装实体的瞬态驱动

[桌面和脚本共用的原生入口](../../application/native.py) 先用 `run_geometry` 建立同一装配。单独求场时，`solve_static` 使用指定实验时刻的各组电压，只得到该时刻的静电快照。离线读取用 `static_samples`。追踪时，`solve_electrodes` 接收完整波形和实际出生，以最早出生加 `Study.duration_s` 统一截止。`Study.field_step_s` 指定场步长上限，零值时沿用粒子步长上限 `Study.max_step_s`。额外粒子输出时刻 `particle_times_s` 相对最早出生给出。已发布的无碰撞运动可用 `read_native_motion` 离线重选观测面。

首次写入 MPH 或求解临时空间缺少估计依据时，可在 `NativeSettings.exploration_mib` 明确给出每个原生动作的[磁盘探索额度](../../execution/README.md)，单位 MiB。默认值零不提供本次额度，工作站原有策略仍有效。求解次数另行授权。

**复用已求场。** 从原始实体解改变确定性释放行时，用 `trace_saved_field(scope, bin_dir, version, work, original, source)`。这是一次新的粒子求解。需同物种、同一实验纪元、相同释放时刻集合、域内出生和不受粒子反馈影响的已保存场。继承并核对原几何、驱动、网格、场时刻、力表达式与边界。禁止气体碰撞、串接重追踪和把探针表当连续场。

新增出生位置时，传入原安装后的 `geometry` 和原有的 `ideal_grids` 核对几何签名。新求解和新增位置都拒绝可判定的实体内部出生，外包盒包含不能证明在真空内。孔、理想栅和实体表面分别处理。需要精确内核的形体仍需原生核实出生及运动。仅重排或改变速度可沿用原出生位置。单独提取场只登记场与读回，不提供新轨迹或沿程受力证据。

**恢复范围。** 实体电极的 `drive.MOTION_FILES` 对应属性与读回表，独立读取优先选 `readback`。`field` 可能只来自重开。重追踪须核对原求解的 `drive.FIELD_FILES` 与 `saved_field_inputs`，后者只检查已有记录和模型前提。另按实际保存的数据集、选择、变量、外部输入与时空范围核实。部分域解不能推断整机可继续，插值输出帧不能充当全部内部步。轻量设计、网格、含解模型、压缩重存和已提取结果分别判断。可能回退为求解的 `-recover` 必须按执行动作单独授权。

**归档配套。** 读回、使用已存解、重新构建各有自己的必要输入。按生产时记录、确定的输入副本和已有原生检查绑定。已导入的内嵌数据是否足够，取决于用途。仍需重读的插值表、几何等外部文件要带入或列为外部条件，关系待核时明确标为未知。不得仅凭 MPH 存在、大小或压缩方式断定可独立重建。失败后的独立保存证据不改变原试次状态。

保存场位于 `sol2`。另建可见的 Trace only in stored electrode fields 研究，只选粒子物理，施力按本步时刻读取原场。新释放须重新建立粒子自由度，禁止直接续跑旧粒子求解序列。核对求解前后网格顶点和四面体、场与施力探针、面号及实际求解阶段。原研究仍保留，粒子数据集指向新的 `sol3`。仅复用网格的 `solve_saved_mesh` 会重新求场。批量改变成员可能改变积分步，须按实际研究核实数值等价。

已有实体模型的 `drive.json` 与 `input.properties` 可直接[离线提取穿面](../../compute/README.md#求场飞行与补提取)。`drive` 读取的是实验时钟上的粒子输出帧，可能比求解器内部步点稀疏。无法从碰撞计数推知两帧之间的速度跳变，带气体的碰撞记录不得作为连续轨迹插值。它们仍可用 `electrode_result` 读取。

从 [drive](drive.py) 调用。输入只取已建的原生几何、同一份安装后 `ElectrodeSet`、`DriveTable` 和原出生母群。不传部件或装配对象，不按仪器名称分支。平行参考间隙与实体共用电压、时间步、场力耦合和求解器设置。

```python
work, result = solve_electrodes(
    run.scope("solve", compile_first=True), bin_dir, version, geometry_work,
    electrodes, drives, source, bounds_m=(lower, upper), mesh_level=level,
    probes_m=points, times_s=output_times, max_step_s=step,
)
```

- `geometry_work` 取 `run_geometry` 建模试次。核对定义及安装顺序。有独立测量的扫掠体沿用同一建模试次验证过的安装包络（m），不按内核显示余量扩大计算域。在副本上用外盒减实体。要求一个连通运动区域、不共享边界面的具名电极和六个绝缘外表面。显式给边界及网格级别 1 到 9 或局部精度。测电势可放在电极面上，真空探针不可落入金属内部。
- 三维装配有理想透明栅时，建模与 `solve_electrodes` 都传同序的 `ideal_grids`。栅面严格在外盒内，保留实际孔径和姿态。按安装实例与电势组接入同一实验时钟，允许与边框共用电压、独立驱动或接地。实体边框仍为 Freeze，栅面在粒子步逐张显式设为 [Pass through](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_math.06.04.html)。重开核对两套物理场的选择、驱动与穿越条件。`grid_faces` 按装配栅序返回原生面号，独立于终止壁面。理想栅不预测真实网丝截获。
- 布尔运算后检查每张栅的选择非空、互斥、[两侧都是真空](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.042.html)，允许同域两侧或跨栅连通的子域。[渲染网格面积](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.047.html)随剖分变化，沿用建模面积复核容差，不能据此调整孔径。栅面上核电势，法向场分两侧取样。有栅时拒绝跨面恢复及依赖恢复的半周投影。6.4 已核倾斜圆栅和三张有限矩形脉冲栅的双向通过，另核折返与实体边框接触。到达时刻、边缘场仍须按目标独立收敛。
- 单独检验粒子积分误差时，保持 `max_step_s` 与输出表不变，另传较小的 `max_particle_step_s`。前者控制场和公共采样，后者只收紧追踪器上限。显式输出时刻优先于自动插入的邻近步点。同一实验时刻的观测和开关保留开关在模型中的时刻。不同物理边沿、不同出生或两次观测不可分辨时拒绝输入。
- 默认直接使用电势的原始导数。要独立检查单元间导数跳变，显式传 `recover_field=True`，Electric Force 的三分量均在场解内取 `ppr`，不改变几何、不要求对称。只有要检验理想半周对称模型时，才显式传 `axial_half_turn=True`，已含一次恢复。轴取外盒横向中心、平行实验 z。须证明外盒、逐实例实体和每组接线绕该轴转 180° 后不变。按实例、组、完整局部形体和轴向位置匹配，半转后的姿态要能逐件配对，横向中点须与盒中心严格一致。仅已知自身半转不变的同轴盒、圆柱、椭圆柱、圆台或单个同形贯通孔可省去局部朝向的半转。倾斜杆、截切体等必须有确切的对置副本。失调、不同组恰巧同压或无法证明时拒绝。粒子出生无须成对。投影不能用于补救不对称仪器，也不能证明离轴场已收敛。
- 在 Electric Force 核对先恢复、再取两点、最后投影的顺序。原始有限元电势连续，同一坐标在[相邻单元的导数](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_results.37.211.html)却可不同。直接 `Interp` 与 [at3](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_definitions.21.039.html) 恰选不同单元时，轴上半和也会跳。两处都在同一个 `sol2`、同一时刻、同一真空域先取 [PPR 恢复的电场](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.22.html)，再把对侧矢量转回。横向取半差，纵向取半和。横向相对位移共用 10⁻¹⁵ m 舍入，仅限可忽略此尺度的研究。不得跨真实场跳变恢复，禁止给轴上点单独改值。
- `field_v_m` 保留原始导数。单独恢复时 `recovered_field_v_m` 和 `force_field_v_m` 共用同一组三分量。显式对称时 `recovered_field_v_m` 是独立探针取得的投影输入，`force_field_v_m` 是实际施力表达式的同点值。先报告恢复对原场的影响，再用 `PotentialSymmetry.fixed_point_force_residual_v_m` 比较恢复场和施力场。另在成对离轴点独立重算半和、半差，核对原场、中心和偏心轨迹随网格的变化。轴上横场抵消和重开相同都不能证明轴向精度。旧双列记录无恢复场，不能补作三列证据。
- 装配路径的各级名称、实体名和组名各用 ASCII 字母、数字或下划线。几何树的 Electrode、Grid 和累计选择的 Potential 显示完整路径。[几何读回](modeling.md#几何改动)按机器标识核对实体、分组和实际选择。壁面只分离末端实体名。原生面编号随布尔操作变化。取差集后的每个实体选择，按安装实例和电势组合并到 Electric Potential，按安装实例和实体分别建 Freeze 壁。外壁另列。实体没有边界面、重复认领同一面、选择错误或状态证据缺失均拒绝。冻结只说明接触或出域，吸收另需科学依据。
- 在 Parameters 和 Drive channels 按 Description 核对电源全名。变量的 `ms_u` 序号只区分可能同名的原生拼写。沿 Electric Potential 的 V0 查回各项系数、偏置及参数，核对实际所选表面与重开取样。平板参考题保留原有左右极板参数。多间隙按相邻两极命名。
- 没有 Disappear 壁时，`cpt.fs=4` 表示意外消失。核对实际出生后按原 ID 报出整组消失者，拒绝给出该批收集率。查求解器壁面求交警告、曲面附近网格和时间步。独立改变一项并复核完整母群。不得把最后位置就近归给电极。这条限制不改变显式 Disappear 壁另存接触证据的规则。
- 一次只接收一个非空、同物种、非零整数电荷态的独立母群。模型零时刻对应最早出生。按精确出生时间稳定排序，同刻共用一个 [Release from Data File](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_math.06.27.html)，逐行内嵌位置和速度。各节点的 `rt` 均显式设置并加入输出时间表。出生须早于观察终点，时钟不可区分时拒绝，不量化或合并不同出生。按原相对时刻逐帧核对原生场和轨迹，禁止容差配帧。仅绝对时间减去起点再加回时允许差一个相邻浮点值，须能唯一反查且不与驱动切换重合。场和所有粒子的该帧统一恢复原出生时刻。`times_s` 给从零递增的相对秒，另用 [`particle_times_s`](particle_tracing.md#粒子不动图空或步长骤降) 加密轨迹输出。`time_s` 与 `particle_time_s` 分别给出场和粒子的实际实验时刻，`potential_v`、`field_v_m` 按时刻和探针排列，矢量末轴为 xyz。无气体时 `tracks` 保持原 ID 和出生顺序，可直接做公共穿面分析。用 `cpt.st` 和壁面记录截断冻结尾段，`cpt.fs` 在早期输出帧也可能是最终状态。
- 6.4 实体追踪已用六个乱序入射粒子核对三次分时释放及重开。当前独立路径显式选择牛顿方程，关闭相对论修正，物种自定义，质量按 kg 给定。逐节点指定粒子属性、时刻列表、文件列并保留全部输入行。打开释放统计与状态记录，禁止复用槽位。用 `cpt.releaseindex` 对释放节点，`cpt.pidx` 对原生槽，[实际释放时刻](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/ParticleTracingModuleUsersGuide.pdf#page=44) `cpt.rti` 对模型时钟，再逐行核质量、电荷、位置、速度并恢复原整数 ID。出生前可能已有编号与末态，但不得有运动数据。出生后缺测或变种均拒绝。旧解缺统计不能补认。连续流先评估不同出生时刻数和输出规模。
- 原生 [Ionization](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.09.html) 单母电子对照中，原电子继续运动，两个新增物种分别绑定电子和正离子属性。打开碰撞计数，逐项核对放行选项和[次级容量](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_math.06.02.html)。容量 4 时实际新增 2，容量 1 时只新增电子，求解仍正常结束。核对事件、警告、`cpt.nsr`（已释放）、`cpt.nsu`（未用槽）、各产物状态和实际物种。空槽也有编号及默认物性，释放序号不能指认母粒子。实体驱动入口仍只接收独立母群，拒收额外槽位。
- [电离碰撞理论](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.34.html)规定新增电子与离子初始静止。无场长管的恒截面、N₂ 母离子与 Ar 有效通道均重现了静止产物。该假设不等同于指定三体能量与动量分配。不能把第一帧速度当成出生瞬时速度。用碰撞节点的实际选择核对受影响物种，子项设为 FromParent 时读取父项密度与摩尔质量。原生电离试验含可变质量矩阵，显式积分不适用，本例采用隐式广义 α 求解。
- [Null collision method, cold gas approximation](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.04.html) 描述碰撞检测。不能据名称把背景温度记作零。另查父节点的 T、流速、物种和反应子项来源。无场 70 eV 恒截面氮气试验，默认 293.15 K 和显式 0 K 的单次主电子能损分别为 15.5673–15.6018 与 15.5812–15.5858 eV。零温时再扣除由主电子动量差计算的冷靶反冲能，与 15.581 eV 之差小于 2×10⁻⁷ eV。该项用于核对主电子散射，不得补写成静止产物的动能。
- 6.4 实测，产物初值中直接取 `cpt.pidx` 得到产物自身槽号。原电子释放时用零导数辅助量存 `mslaunch=cpt.pidx`。Ionization 新产物同时取 `msparent=mslaunch` 和 `mslaunch=cpt.pidx`，前者记录直接母槽，后者供下一代继承。另存发生时刻和坐标。按释放表映射原始整数 ID，按母槽、发生时空、物种和每母计数核对。时空匹配不唯一时保持未知。禁止按相邻槽配对。零导数辅助量仍可能有数值噪声。实测辅助槽号偏离整数约 10⁻¹⁴，同一事件的两个产物按浮点时空完全相等分组会把 21 组拆成 22 组。辅助槽先核有限值、唯一近整数和有效范围，再同原生 `pidx`、母槽与计数交叉核对。时空公差须能分开相邻事件。禁用直接截断或将原始整数 ID 转入求解变量。三母电子场中试验有 21 次电离，第一代 16、第二代 26 个产物。容量减到 1 的另一解有 12 次电离，仅一个产物。
- 产物辅助初值直接读取 `cpt.vx/vy/vz` 时，同一对电子和正离子读到相同的高速值，与实际两种运动不符。不得当作产物初速度，首个可见帧也不能代替出生瞬间。增加记录量还可能改变随机历程。[6.4 碰撞理论](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.34.html)规定该 Ionization 模型新增的电子和离子均从静止开始。本机零场对照 `08ea76260979` 中三个入射电子各有一次电离，六个产物从首个可见帧起位移和速度均为零，独立重开一致。有场时首帧速度已受加速影响。零初速只能注明来自该模型假设，不能当作测量值、母电子散射速度或其他反应的通则。真实能量分配与截面适用性待验。冷气体近似按零背景速度计算碰撞频率，界面有温度值不证明采用了热靶频率。
- 只要实体电极场时，`stored_field(work)` 从 `input.properties` 和 `drive.json` 读已有测点，不打开 MPH。`read_stored_field(run.scope("read", compile_first=True), bin_dir, version, work, model=..., probes_m=...)` 可显式绑定原版或压缩重存版，默认同目录 `drive.mph`。核对实际驱动、面选择、`fdata/sol2`、精确输出时刻及测点。只接收单一明确工况，[多个外部参数解](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/api/com/comsol/model/SolutionInfo.html#getOuterSolnum())须先显式分开。空解、无效位置或缺值不能自动外推或启动求解。`StoredField` 按实验时钟区分原始场、恢复场和力表达式，不能据此断定粒子实际运动。
- 需要运动时，`electrode_result(work, source)` 离线读数。`read_electrodes(run.scope("read", compile_first=True), bin_dir, version, work, source)` 另开已求解 MPH 副本，复查设置与结果，不重算。两者都要求原母群及出生核验，不能从原生行号或摘要重造稳定 ID。可显式传 `probes_m` 替换本次读取的测点。测点参与读取身份，原求解、粒子和时间表均不变。曲面离散会改变实际位置，不能用域外自动外推证明电极电势。求解和重开都返回工作目录和 `ElectrodeResult`。
- 需要在原网格比较场求解器时，用 [`solve_saved_mesh`](modeling.md#网格与场) 明确提交新计算。原求解有内部错误时，读回仅供诊断。

## 气体弹性碰撞

实体追踪 `solve_electrodes` 可传 `elastic=ElasticBath(gas, channel)`。只接受与母群匹配的单组分均匀或[沿轴变化](../../fields/theory.md#给定气体分布)的等温热气浴、各向同性正的定截面弹性碰撞。[DriveRun](DriveRun.java) 在运动域建 Collisions 和 Elastic。指定粒子属性、数密度 m⁻³、摩尔质量 kg/mol、温度 K、流速 m/s、截面 m²、按求解器时间步检测及计数。构建和读回均核设置。不得为加速换用[冷气体近似](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.34.html)。

该检测方式每步至多处理一次碰撞。按每个粒子实际出生处的热浴碰撞率 ν 检查粒子步长上限（至多取剩余时长）。若 νΔt ≥ 1，建模前拒绝。显式给出远小于平均自由时间的 `max_particle_step_s`，单独选择电场输出间距。还须覆盖下游最高密度和最大相对速度，以细步对照检验计数、漂移及能量分布。通过出生检查不能证明碰撞已收敛。

需要改变弹性碰撞随机历程时，传 `collision_argument=5241` 这样的非负 32 位有符号整数。不传时使用 Generate unique arguments。传入时在带电粒子追踪的[随机数生成方式](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_modeling.05.13.html)核对 User defined，若物理接口隐藏高级项，通过 [Show More Options](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_environment.18.40.html) 展开。核对 Parameters 的 `ms_collision_i`，在 Collisions 看附加参数 `i` 对它的引用。6.4.0.293 的定截面单通道对照中，Elastic 页无独立随机参数框。只经 API 改该子节点的 `i`，两对各 128 个粒子的保存结果均逐字节相同。仅改父节点，63 个粒子的首个非零计数帧或是否发生碰撞改变。只提供父节点参数。它不能指定跨软件共用的事件序列。

沿轴变化时在 Parameters 核对 `msgas` 开头的 SI 数值（节点序号从 0 开始），在 Variables 核对空间表达式，在 Collisions 确认实际引用及单位。对保存解用粒子求值逐帧对照 `msgasn` 和 `msgasvx/vy/vz` 与实际位置。两区阶跃和三环梯度已核，变更密度的请求被原生重开检查拒绝。

若需要碰撞时刻，在求解时传 `record_collision_times=True`。打开模型核对辅助变量 `mslast` 初值与变化率为零、Collisions 赋值 `t/1[s]`、Elastic 沿用父节点。[按求解器时间步检测](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/ParticleTracingModuleUsersGuide.pdf#page=157)时，记录的是原生判定所在步的起点，可等于上一输出时刻。`last_collision_s` 以实验秒表示，首次碰撞前为 NaN。只在已开启记录且相邻帧计数最多增加一次时调用 `collision_times_s()`。同帧多次只能确定末次，禁止复制时刻。没有受撞气体速度和散射前后状态时仍不能逐事件复算。

按原出生顺序从 `collisions` 取实验时刻、位置、速度、非递减累计次数 `cpt.coll1.Nc` 和终态。计数不能推断帧间碰撞时刻，故 `tracks` 留空，禁止据此插值过面。用 `result.recorded_snapshots(result.time_s[rows], velocity=True)` 取实际记录的实验时刻与原始 ID。默认只取位置。这里的记录指软件输出帧。即使步进为 Strict，也应区分界面的 Output times by interpolation 与内部步，不能声称掌握所有子步。不得以相近点、帧间插值或冻结尾帧补成完整占据，保留未出生、已知损失与缺测的区别。同设定重算零场样例逐字节一致，未证明随机序列可跨模型、分批或求解器调整复用。此入口未接入一般流场、统计输运和电离产物。

## 多路电压和瞬态参考间隙

[voltage_settings](voltages.py) 按实际节点标签一一绑定已解析的 `DriveTable`。`epoch_s` 是模型零时刻对应的实验秒。`parameters` 和 `variables` 用无量纲 SI 数值，`ms_t` 恢复实验时钟，`potentials` 恢复 V。边沿 `events_s` 和采样横坐标按模型秒给出，比较开关时刻直接用模型时钟，避免加回大时间偏移时跨过边沿。

采样点写入 Global Definitions 的[内嵌插值表](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_definitions.21.067.html)，不重采样。线性直接查表。保持前值由 Variables 的 `if` 选已到达的节点，禁用最近邻替代。周期、末点、区间外置零、比例和参考电压在表达式中落实。拒绝外推时按实验秒传 `window_s`，有效段缺覆盖在启动前拒绝。表的常数外延不能作为允许外推的依据。

[solve_cell](drive_cell.py) 用 `run.scope("solve", compile_first=True)`，依次传安装目录、版本、沿 z 排列的组、驱动表、同种同刻释放的粒子。显式给 `width_m`、`gap_m`、从零递增的相对 `times_s` 和 `max_step_s`，独立收紧粒子步用 `max_particle_step_s`。`gap_m` 可统一或逐段指定，`mesh_level` 取 1 至 9。只用于平行真空间隙，所有粒子须在外盒内完成观测。中间等势面是假定完全透明、没有材料的理想网。每个内界面在粒子步必须有指向同一选择的 [Pass through](https://doc.comsol.com/5.3/doc/com.comsol.help.models.particle.sensitive_high_resolution_ion_microprobe/models.particle.sensitive_high_resolution_ion_microprobe.pdf#page=11)，重开核对激活状态、选择和条件。不显式定位场跳变时，即使每区的场都精确，往返冲量也可能错误。收紧步长不代替过界定位。实体孔板、丝网和边缘场另建真实几何。

已有导出先用 `cell_result(work, source)` 按出生身份读数组。确需重开才用 `read_cell(run.scope("read", compile_first=True), bin_dir, version, work)` 读取副本，不重算。求解与重开返回工作目录和 `(t, field, track)`，离线读取只返回后三项。按 SI 读取相对首个出生的局部秒、四行 V/Ex/Ey/Ez 和形为 `(6,粒子,时间)` 的 xyz/vxyz。`cell_tracks` 逐槽查原生编号、质量、电荷、释放时刻、初态与全程在飞状态，再按原出生表还原实验时钟和 ID。缺状态的历史单粒子数据只读数组。场的末轴交替排列极面中心和间隙中点，比较场取中点，内极面两侧场可不同。

两步研究在已存场之间插值。开关前后各保留场步上限的 $10^{-7}$ 作为邻点间隔，受时钟分辨率和相邻事件约束。不得合并用户时刻或相异开关。阶跃若被线性过渡代替，冲量会产生约半个过渡间隔的提前。独立改变开关附近场输出、粒子积分和穿面附近粒子输出，三者分别核验。

[DriveRun](DriveRun.java) 在一个研究中先求时变电场，再追踪。核对每组 Electric Potential 的选择和 V0、粒子释放与物种、[Electric Force](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.22.html) 三分量引用的 `sol2` 同时刻场、粒子解 `sol1`。

**桌面读图。** 电势 `V` 和原始场强 `es.normE` 图与探针共用 Electrode fields（`fdata → sol2`）。启用恢复时另看实际施力轴向场图，半转模型还保留投影前的轴向场图。在 Electric Force 逐分量核对 `withsol` 的时刻和表达式。恢复已写在场解的 `ppr(...)` 中，Advanced Settings 下的额外恢复开关保持关闭，不得二次恢复。轨迹图用 Particle motion（`pdata → sol1`）。保存和重开均检查图组、子图继承、表达式与解。旧模型缺少绑定时不通过此项核验，不回写原件。

切换时刻后点 Plot，核对图内时间再与探针对照。用脉冲前、平台内、关断后三帧排除旧画面或错解，静态图不足以发现错位。近匀强场的自动色标可将舍入量级的差异铺满整个色带。检查量纲、色标范围和实际探针极差，跨帧比较用相同范围。手动场步和严格粒子步都须逐点还原指定的模型秒，禁止用相对容差把开关两侧当作同一时刻。

核对[时间求解器](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_solver.51.51.html)先看 `odesolvertype`。研究的两步与对应求解器都显式设置并复核相对容差 `1e-8`，逐步核对时刻表。电场步只启用静电，粒子步只启用追踪。电力、粒子属性、释放、碰撞和记录接触的壁都指向粒子步。不能从生成解成功推断研究树中的步骤和容差正确。场用隐式 `timemethod` 的一阶 BDF 手动步并保存实际步。场求解关掉 `Update scaled absolute tolerance`，避免周期电势过零时更新缩放导致缩步。用输入中的 `field_rescale` 核对保存模型，旧试次缺此项只按当时的默认开启复核。粒子用显式 `timemethodexp` 的严格 DOPRI5 与步长上限。时间网格加入边沿及两侧短步，逐点精确核对两套实际时刻和数组。帧数相同仍可错位，报出首处、实测与要求的时刻及受影响帧数。禁止改标签或插值冒充原来的场解。曾在联立求解时看到 100 V 脉冲过冲到 142.1875 V。改变初始化、步进或插值后，须复查开关前后和平台内的电压、场与冲量。

**磁力。** 在实体或参考间隙中用 `magnetic_field=` 指定单独的实验系均匀磁场。全局参数 `ms_bx_T`、`ms_by_T`、`ms_bz_T` 乘 1 T 后绑定粒子步的 Magnetic Force，范围与 Electric Force 一致。带磁力时显式选 [Newtonian, first order](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/ParticleTracingModuleUsersGuide.pdf#page=36)，同时积分位置和速度，避免含速度的洛伦兹力破坏显式积分所需的质量矩阵。无磁力仍用 Newtonian。两者都核对严格 DOPRI5 及步长上限。检查方向、漂移、展开相位和全程位置，不能只看末速度模长。此入口不接受非均匀场图。

### 轴对称静磁场

[磁场入口](magnetic.py)和 [MagneticRun](MagneticRun.java) 使用 AC/DC 的 [Magnetic Fields](https://doc.comsol.com/6.4/doc/com.comsol.help.acdc/acdc_ug_magnetic_fields.08.031.html) 稳态求解。实验室 Z 轴为对称轴，`bounds_m=((-R,-R,z0),(R,R,z1))` 描述有限空气圆柱。外边界为磁绝缘，空气半径和轴向长度影响解。二维截面上用三次单元求环向磁矢势。每个部件以 `r_m`、`z_m` 两组起止值定义矩形截面，实体可接触，不能重叠。

| 部件 | 界面对应及输入 |
|---|---|
| `winding` | `turns` 匝、`current_a` A，在截面内均匀分布外加电流密度 $J_\phi=NI/[(r_1-r_0)(z_1-z_0)]$。正向从 +X 转向 +Y，内径必须非零 |
| `permanent` | 固体安培定律的剩磁模型，`remanence_t` 沿 Z 带符号，`mu_r` 为常数相对回复磁导率 |
| `pole` | 固体安培定律的线性相对磁导率 `mu_r`。不含磁饱和、磁滞和涡流 |

`solve_magnetic` 只求场和保存 `magnetic.mph`。打开模型可查参数、域选择、材料关系、绕组和磁通密度图。`read_magnetic` 绑定已存模型，独立重开，按唯一的半径与高度直接读取 `mf.Br`、`mf.Bz`，再还原实验系三分量 T 和原测点顺序。轴上径向分量按对称性为零。测点必须在真空内。[导出磁场图](../../application/magnetics.py)还要求整个矩形采样区避开实体，按 xyz 顺序排列。该图可用于仓内追踪和 SIMION，COMSOL 的粒子磁力入口仍只接均匀场。

**实测范围。** 6.4.0.293 在半径 30 mm、高 60 mm 的空气域内，用第 1 级自动网格求解并独立重开。内外半径 4、6 mm，轴向 $[-1,1]$ mm 的 100 匝 1 A 绕组，在轴向 −6、−3、0、3、4、6 mm 的六点相对无界毕奥–萨伐尔积分差 0.31%–1.48%。同半径、轴向 $[3,5]$ mm 的永磁环，剩磁 0.08 T、相对回复磁导率 1，六点与无界均匀磁化环解最大绝对差约 58 µT。另已重开绕组、永磁环和相对磁导率 100 的磁极组合并导出 9×9×33 网格。误差包含有限边界与离散影响。二次单元在同绕组精确轴点曾偏离约 10%，原生 PPR 在部分近轴点放大误差。实际设计应分别核对空气域、网格及采样间距。

### 模型交付

对已核对的模型试次用 [export_model](batch.py) 逐字节复制独立 MPH。另存派生版本用 `derive_model(scope, bin_dir, version, model, design_only=…, optimize=…)`，只允许准备动作。`design_only=True` 明确排除计算数据，不能用于读解。选择保留计算数据也须实际重开核实内容。在 6.4.0.293 的批处理私有首选项中，`speed` 选速度，`size` 映射到原生 `filesize`。不改全局设置，不用批处理中不受支持的 `ModelUtil.setPreference`。重开已存几何或解无需把临时目录一起交付。需重新导入的外部 STEP、数据表或释放文件须另外交接并验证重建，不能仅凭可显示旧解就承诺能重新求解。

读回平板只产生 `plate.json`，按窗口取固定粒子用 `particles.jsonl` 和一份布局摘要。原生缺席量用 null，原始粒子编号按整数传递，跨窗重复行必须一致。

## 热发射耦合

[solve_emission 与 read_emission](coupled.py) 只接已经配置热发射、静电和粒子场相互作用的 MPH。要求具备所检查的 `std1/bcpt`、`cpt/te1`、`epfi1`、`part1 → sol1` 和末时刻 `gev1`。发射系数按 A/(m² K²) 指定。分别指定发射位置数 `emission_sites`、每位置的速度采样数 `velocity_samples` 和反馈次数 `iterations`。前两项分别绑定热发射节点中的 `N` 与 `Nvel`，第三项同时绑定双向研究步和 `sol1/for1`。指定电力节点的 `recover_field` 与广义 α 求解器的 `max_step_s`。先确认 `odesolvertype` 为隐式，再确认 `timemethod`、步长约束与表达式。显式方法也可能保留未启用的广义 α 设置。需要收紧前段步长时给 `initial_limit=(截止时刻秒, 较小上限秒)`。上述设置纳入计算身份并在重开时核对。逐粒子核对实际释放和权重。位置数乘速度数是本例的请求量。按初始 `cpt.frel` 求每个粒子代表的电子数率，乘元电荷后按实际到达集合求和，与计数器电流的绝对值核对。采用均匀速率间隔时，不能直接用粒子数比代替电流比。用当前解重建 `gev1` 绑定的结果表，列为电流 A、电势最低点 y 坐标 m 与电势 V。求值出错也保存已求出的模型。单独读取时打开独立副本，核对绑定、单位、唯一行和重新求值的三项结果。原模板的相对误差表留空，参考值的适用性由研究者确定。对照 [COMSOL 平面二极管](https://doc.comsol.com/6.4/doc/com.comsol.help.models.particle.planar_diode/planar_diode.html)，不将该模型的几何、物性或精度外推给电子枪。

需要追查势垒时，向 `read_emission` 提供有序的 `axis_y_m`，在三项表值后另得只读的 y、V、实际施力用 Ey 三列，均为 SI。仅适用于 x=z=0 为轴线、`dset1` 绑定同一解的平板模型。取末次静电解，按电力节点选择 `es.Ey` 或 `ppr(es.Ey)`，不改已保存的模型。全局表值、沿轴电势与按实际电场计算的[势垒](../../physics/emission.md)须分列。

在 6.4.0.293 的 1 mm、100 V、2500 K、4.5 V 例中，原模板表曾在重新求解后仍显示 −178.16 mV。现将同一解的表格和独立重开结果逐值核对。发射系数为 110、迭代 3 次时，电流约 −58.30 µA，最低电势为零。系数为 1.1×10⁶ 时，1 次与 50 次迭代的电流分别为 −0.58300、−0.26874 A，后者最低电势约 −178.313 mV，对应 y 为 12.782 µm。与模型所列额定参考值相比，电流、最低电势和位置的偏差分别约为 5.99%、0.59%、12.0%。这组证据支持空间电荷反馈机制，未验证网格、粒子采样及迭代充分收敛。
