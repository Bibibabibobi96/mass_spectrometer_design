# OA → 单反射 TOF

[Instrument](instrument.py) 保留 `accelerator` 和 `downstream` 两个设计，用 `oa_placement` 与 `tof_placement` 分别安装到实验系。共用原始出生和时钟，经过接口时保留身份和权重。[解析与独立数值追踪](../../tracing/README.md#选择追踪算法)使用同一组相容的共轴场段和安装后的背板。装配指定首次负向穿过 `("tof", "detector")` 有效面时停算。研究入口 [run_case](../../../../research/oa_single_reflection_tof/run.py) 的 `plane`、`direction` 和 `crossing` 只选择分析事件，不改变该停止条件。共轴示例中，三粒子在 60 µs 截止前共记录 18 次有效穿面和 3 次转向。解析与数值路径的穿面顺序、方向和终态分类一致。这项检查共用同一轴向模型，不验证三维端场。要判断是否联合聚焦，读[焦面与到达时间](theory.md)。

## 几何与投影

`Instrument.accuracy` 按本装配直漂移的假设，自动合并 OA 的三个栅间隙、TOF 实体镜各级和出口到镜入口的有限通道。OA 按间距、实体镜按环厚和环净距的较小者分别除以显式分段数。尺寸、安装位置改变时从局部定义重新构造。工况给整体、漂移区尺度及端部余量，需另验网格和时间聚焦收敛。弯曲通道应单独给出依据。

只取共轴示例仪器时，调用 [coaxial_example](coaxial.py)。只取观测面用 `instrument.planes`，无需生成电极。`instrument.layout` 交付与部件分离的安装几何。用 `geometry = instrument.layout.electrode_geometry` 取得 STEP、COMSOL 和 SIMION 共用的实体。需要带驱动和通孔检查的离散投影时用 `project_grid(geometry, drives=instrument.group_drives(), ideal_grids=instrument.ideal_grids, required_bores=instrument.required_bores)`。共轴解析计算要求两件只平移，OA 出口中心与 TOF 漂移入口中心的三维偏差不超过 10⁻¹² m。单独移动一件后不能仅凭轴向间隔为零认定共轴。其电压与脉冲仅用于该软件示例。研究中的 `demonstration` 另配实验系出生母群，未指定时按 OA 第一间隙和位姿放置三个示例粒子，权重为 1、2、1。它们组成示例的完整统计母群，额外的灵敏度扰动分别追踪。

**改压时保留基准。** `Instrument` 固定两个实例和各自位姿，按 OA 已定义的组名保存只读驱动表。显式驱动给出该组实际电压，未绑定的组使用部件静态电势。只改部件静态值不会改写已绑定的脉冲。共轴示例要联动两者时重新传入 `potentials_v` 构造。仅扫描一路脉冲时用 `dataclasses.replace`，其余驱动、实例与原出生均可复用。

```python
from dataclasses import replace
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import coaxial_example

original = coaxial_example()
pulse = replace(original.drives["repeller"], amplitude_v=101.)
candidate = replace(original, drives={**original.drives, "repeller": pulse})
```

另行复原[历史几何](../../../../research/oa_single_reflection_tof/run.py)时，旧版 3fe1abfe 的 43 个实体中，屏蔽壁与探测器相交约 307.45 mm³，点 (58, 0, −0.5) mm 同时落入两者。原装配未通过。独立示例冷读 10 个 STEP 实体，无体积交叠，屏蔽筒端盖与筒壁接触，最小正间隙 3 mm。COMSOL 6.4.0.293 原生建域和冷重开均有 10 个独立实体域及 4 张理想栅面。逐件体积与栅面面积相对误差均小于 0.03%。SIMION 8.2.0.11 在横向 0.5 mm、轴向 0.25 mm 格距下，含四栅的 18,130,854 个原生节点全部匹配。尚未证明真实场、碰撞和完整轨迹一致。

`run_case` 的改参示例中，第二中间栅 30 → 70 V，ID 1 的解析到达时刻从 33.355853 变为 33.705365 µs。共轴单级示例需 OA 的两张中间栅、出口栅和反射镜入口栅。第一张栅与开孔环同组，仍须补足孔内等势面。0.5 mm 等距网格和横向 0.5 mm、轴向 0.25 mm 网格均已核对四张栅。原 0.4 mm 等距投影只查过实体，现有示例栅面不能全部落在该格点上，拒绝取整。只有解析计算时无需生成网格。

## 解析和历史轨迹

共轴解析按空间次序把 OA 四个边界与反射镜入口、中间栅（若有）、背板接成一份 `AxialVoltages`。OA 出口栅到反射镜入口栅之间仅在两端等势时为零场。这个近似忽略边缘场与侧壁。独立反射镜示例默认漂移两端等势。软件投影用 `Instrument.group_drives()`，保留所有实际组和理想栅，包括接地组。

独立示例从各自出生计时得到 33.355853、32.825838、32.327357 µs。出生 z 扰动从 10 减到 5 µm 时三个共同 ID 都保留，细档到达斜率约为 −44.32、−14.96、18.54 µs/m。

**时间零点会改变比较结论。** 仅将第二中间栅从 30 改为 70 V，两组三个粒子均到达。从各自出生计时的样本极差由 1028.496 降至 748.399 ns，从共同脉冲计时则由 30.015 增至 251.601 ns。前者包含不同的脉冲前等待时间。两项均为理想轴向示例的极差，不能当作峰宽或据此认定分辨率。

**均到达也可能没有斜率。** 默认工况下以 `delta_vz_m_s=0.1` 扰动零轴向初速。负向扰动使粒子在 OA 内多一次折返，正向没有。五次均观测到三个粒子，三个 ID 都在 `changed_branch_ids`，没有可以计算斜率的稳定成员。各档未到达另见 `unobserved_ids_per_run`。

**分别调谐再比较。** [focus_scan](../../../../research/oa_single_reflection_tof/run.py) 在同一示例母群上只调第二中间栅。漂移长 100、105、100 mm，从 30 V 起，在 10 至 70 V 内以 10 V 逐级缩小到 0.625 V，观测到 60 µs。前两组各测 12 点，最小已测共同脉冲极差分别为 18.616 ns（39.375 V）和 15.250 ns（19.375 V）。重复的 100 mm 组直接共用结果。两个留选点用独立轴向积分复核。仅限三粒子理想示例，不能推广到实际仪器或据此报告最优分辨率。

历史 0597 只证实三粒子从 OA 过缝。0607 到 16 µs 均未给出物理终止。0629 三粒子撞背板，0633 截至 11 µs 仅 ID 2 撞背板。两次 ID 2 时差约 1.108 µs。出生一致，但留存输出计划只有起点相同，无法定位首次分歧。它们的脉冲是 [0.5, 10.5) µs，不能与冻结几何所附 80.051373 µs 起始脉冲混用。
