# 离子反射镜

单镜只定义入口、内部几何、固定接线和局部反射。安装、镜外漂移、访问次数和探测面由调用者给定。V、W 等路径由实际有向穿越逐次确认，不能从镜的数量推断。

## 有栅镜

[GriddedMirror](gridded/mirror.py) 在局部 z = 0 入射，按 +z 顺序给出各级长度 `stages_m` 和可选实体尺寸。只有轴向条件时可省略实体。实体环的圆外形和圆孔用 `ring_radius_m`、`bore_radius_m` 给半径，矩形改给 `ring_sides_m`、`bore_sides_m` 两个全边长。`ring_sizes_m` 可逐环覆盖厚度和孔，孔填半径或矩形全边长。`None` 继承公共值。

入口 `entrance`、级间栅 `midgrid_i` 和背板前表面 `backplate` 都可作安装基准，随级长更新。理想栅默认用公共孔形。`grid_sizes_m=(("entry_grid", (.008, .004)),)` 只改入口有效区，一级以上可另给 `midgrid_i`。此处与 `backplate_size_m` 均填单个直径或两个全边长。实体背板尺寸和 `backplate_thickness_m` 创建时缺省取环外形和厚度，之后独立修改。

`ring_counts` 逐级给环数，`ring_keys` 按物理顺序一次命名，增删需保留未动环的键。每级 n 个环默认按 i/(n+1) 等距放置。`ring_positions_m=(("stage2_ring_1", .003),)` 令第二级第一环的中心距该级入口 3 mm。按实际环厚逐一检查两侧有净空。

分压按级入口电势加该级电势差的指定比例计算。`dividers` 省略的环随中心位置改变比例。`(("a", .4), ("b", None))` 表示环 a 固定 40%，环 b 另接电源。`static_drives` 先按顺序接入口、级间栅、背板，再按环序接独立环。几何投影 `dividers=None` 缺接线。仅由位置分压时可把端点 `drives` 直接交给 `field` 和独立轴向追踪，其他接线须按实体求场。解析参考不计环截获。

独立追踪用 `upstream_m` 明确入口前等势区长度，额外参考面放在 `planes`，可用 `stop_on` 指定停止事件。背板按给定尺寸限制接触区，纯轴向模型未给尺寸时取理想无限平面。按每个 ID 核对进入、转向、返回。缺事件先查能量、孔径、背板和记录时限。

[聚焦设计](gridded/focusing.py)按已知条件选择求长度 `stage_lengths`、求转向级末电压 `turn_voltage_v`、二阶直接解 `two_stage_voltages` 或有界搜索中间栅 `grid_voltages`。用 `timing_samples` 逐能量复查。推导和失败条件见[反射器设计](gridded/theory.md)。入口条件用相应焦面和入射能量，OA 出生点不自动等于镜的上游焦面。

## 独立基准

[独立反射题](../../../../tests/test_sr_analytic.py)的 100 u 正一价离子以 100 eV 入射，经 0.1 m 漂移和 −2000 V/m 匀强场，从 z = −0.1 m 出发，在 z = 0.05 m、14.397409248 µs 转向，28.794818496 µs 返回，速度反向。时间、位置和速度绝对限分别为 0.2 ns、0.1 µm 和 0.0002 m/s，仅用于该解析题。另核两级镜转向、撞背板、切触和孔径边缘。

## 平面无栅镜

`[key, Plate]` 按物理次序组成 [PlanarGridlessMirror](planar_gridless/mirror.py)，局部稳定键与电势组分别给定。`Plate` 输入外形、厚度、矩形槽宽长及中心偏移，只有末片可以实心。`groups=None` 只给实体，接线需覆盖全部键。零间隙相邻片必须同组。`grounded` 明确列出接地组，其余组独立暴露。局部 +z 指向镜内。`entrance` 对准首片前表面的槽口中心，随槽偏移。`front` 保持首片名义机械中心。双镜安装按 `front` 保持镜距，另提供 `center` 和 `rear` 参考系。

厚度和相邻间隙通过 [stack_positions](../../geometry/stack.py) 决定位置。`anchor` 指定定位片，`face` 取 `front`、`center` 或 `back`，默认首片前表面。固定 `length_m` 时恰有一个 `None` 间隙承担尺寸变化。间隙变负或槽口侵入外边界时拒绝修改。`with_plate(key, …)` 仅改选中片，槽宽用实数或用 `AffineLength` 关联镜内的 `common_width_m`。槽长可直接给出，或设 `slot_m=(width, None)` 并用 `end_margins_m` 给 −Y、+Y 端余量。后者随片长推导槽长和槽心，不能另设 Y 偏移。`pose` 在该片名义前表面中心施加局部刚体调整，带动槽口和测量位置，其他片和名义安装基准不动。位姿调整后须复核真实净空。

## 已知轴向势时的单镜参考

[reflect](reflection.py) 输入入口法向动能除以电荷绝对值 `energy_v`、局部递增的 `distance_m`、实际 `potential_v` 和展开阶数 `order`。有栅镜传 `mirror.edges_m`，无栅镜须另有轴向势依据。`round_trip_s` 的第零项为入口正穿到负穿的时间，后续为能量变化各次幂系数。非单调电势逐级取第一个可到达的阻挡点。末点表示给定剖面的终点，仅有栅镜的实体末端可据此解释为背板。双镜的实际周期另需两侧场和共同参考。
