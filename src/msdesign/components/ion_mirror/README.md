# 离子反射镜

单镜只定义入口、内部几何、固定接线和局部反射。安装、镜外漂移、访问次数和探测面由调用者给定。V、W 等路径由实际有向穿越逐次确认，不能从镜的数量推断。

## 有栅镜

[GriddedMirror](gridded/mirror.py) 在局部 z = 0 入射，按 +z 顺序给出各级长度 `stages_m` 和可选实体尺寸。每级有 n 个等间距分压环时，第 i 环取该级电势差的 i/(n+1) 加入口电势。只改变端点电势时复用设计。独立 `trace` 和 `field` 接收同一份具名 `drives`，稳态用 `mirror.static_drives((0., 240.))`。矩形驱动可替换对应端点，按实验时钟逐段计算。

入口 `entrance`、级间栅 `midgrid_i` 和背板前表面 `backplate` 都可作安装基准，随级长更新。实体环默认继承公共厚度和孔半径。用 `ring_sizes_m=(("stage2_ring_1", .0005, .002),)` 将第二级第一环改成 0.5 mm 厚、孔半径 2 mm，两列可分别用 `None` 继承。环厚须小于该级中心间距。环中心、固定分压、理想栅和背板保持原设定，解析参考不计实体环截获。

独立追踪用 `upstream_m` 明确入口前等势区长度，额外参考面放在 `planes`，可用 `stop_on` 指定停止事件。背板按给定外半径限制接触区，无半径时取理想无限平面。按每个 ID 核对进入、转向、返回。缺事件先查能量、孔径、背板和记录时限。

[聚焦设计](gridded/focusing.py)按已知条件选择求长度 `stage_lengths`、求转向级末电压 `turn_voltage_v`、二阶直接解 `two_stage_voltages` 或有界搜索中间栅 `grid_voltages`。用 `timing_samples` 逐能量复查。推导和失败条件见[反射器设计](gridded/theory.md)。入口条件用相应焦面和入射能量，OA 出生点不自动等于镜的上游焦面。

## 独立基准

[独立反射题](../../../../tests/test_sr_analytic.py)的 100 u 正一价离子以 100 eV 入射，经 0.1 m 漂移和 −2000 V/m 匀强场，从 z = −0.1 m 出发，在 z = 0.05 m、14.397409248 µs 转向，28.794818496 µs 返回，速度反向。时间、位置和速度绝对限分别为 0.2 ns、0.1 µm 和 0.0002 m/s，仅用于该解析题。另核两级镜转向、撞背板、切触和孔径边缘。

## 平面无栅镜

`[key, Plate]` 按物理次序组成 [PlanarGridlessMirror](planar_gridless/mirror.py)，局部稳定键与电势组分别给定。`Plate` 输入外形、厚度、矩形槽宽长及中心偏移，只有末片可以实心。`groups=None` 只给实体，接线需覆盖全部键。零间隙相邻片必须同组。`grounded` 明确列出接地组，其余组独立暴露。局部 +z 指向镜内。`entrance` 对准首片前表面的槽口中心，随槽偏移。`front` 对准同一面的机械中心。双镜安装按 `front` 保持镜距，另提供 `center` 和 `rear` 参考系。

厚度和相邻间隙通过 [stack_positions](../../geometry/stack.py) 决定位置。`anchor` 指定定位片，`face` 取 `front`、`center` 或 `back`，默认首片前表面。固定 `length_m` 时恰有一个 `None` 间隙承担尺寸变化。间隙变负或槽口侵入外边界时拒绝修改。`with_plate(key, …)` 仅改选中片，槽宽用实数或用 `AffineLength` 关联镜内的 `common_width_m`。

## 已知轴向势时的单镜参考

[reflect](reflection.py) 输入入口法向动能除以电荷绝对值 `energy_v`、局部递增的 `distance_m`、实际 `potential_v` 和展开阶数 `order`。有栅镜传 `mirror.edges_m`，无栅镜须另有轴向势依据。`round_trip_s` 的第零项为入口正穿到负穿的时间，后续为能量变化各次幂系数。非单调电势逐级取第一个可到达的阻挡点。末点表示给定剖面的终点，仅有栅镜的实体末端可据此解释为背板。双镜的实际周期另需两侧场和共同参考。
