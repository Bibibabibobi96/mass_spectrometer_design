# 射频多极杆（RF）

[现有实现](quadrupole.py)把有限圆杆几何与理想双曲四极场分开，两者需要分别验证。`CircularQuadrupole.electrodes` 给出四根有独立名称的圆杆，沿 x 的两根归 `x` 组，沿 y 的两根归 `y` 组。各安装实例分别绑定驱动。杆外透镜和下游 OA 由各自部件及装配决定。

| 任务 | 需要的知识 |
|---|---|
| 只改圆杆尺寸或查杆心 | `CircularQuadrupole` 接收内切半径、杆半径与轴向起止位置。`rod_centers_xy_m` 给出杆心，离轴距离为两半径之和 |
| 确认圆杆接线 | `balanced_mode(instance)` 给出 x 组 +1、y 组 −1 的单位响应接线。`group_drives` 在公共偏置上分别加减差分偏置和 RF。差分偏置参数与 RF 一样取单组的幅度。两者合用一个 `balanced` 响应。飞行中按固定比例扫描用 `ratio_scan`，给 RF 幅值斜坡和带符号的 `dc_per_peak`，由此派生差分直流 |
| 施加驱动或核对稳定区 | `IdealQuadrupole` 的场沿轴向不变，用 `driven_by` 得到独立的二阶解析场。核对相位、电压约定和稳定条件时读[四极杆](theory/quadrupole.md) |
| 比较四、六、八极杆 | [高阶多极场](theory/higher_multipoles.md)，可用 [MultipoleField](../../fields/multipole.py) 的 2、3、4 阶对照理想场。已用三粒子核对四、六、八极带关断的理想场穿面和轴向离域。六、八极的真实端场与传输仍待验 |
| 研究出口束质、碰撞和下游接受 | [传输与匹配](theory/transport.md) |

**理想导向段的终点。** 用 `driven_by(wave, instance="guide")` 区分多次安装，按 `entrance, exit_face, side = field.faces` 取得外法向面。单独研究时可用 [Limit](../../tracing/boundaries.py) 指定两个端面离域、侧面孔径停止。若还要进入下游已定义场区，交界处不加离域条件。出口束质面可单独设置更小的有效半径，漏过观测孔径不等于撞杆。

## 证据范围

下面是 Windows / Python 3.11 留存原生对照，误差为对应样本最大绝对差。不能从两粒子外推接受度。

- **RF**　1.1 MHz，时钟原点 0.07 µs，出生时刻 0.23 和 0.61 µs。70 V 的 0、π/2 与 100 V 的 0 相位下，两粒子均过出口，积分至时限。基线逐粒子最大步长 2 ns。100 V 同相位改用 1 ns 原生步长，出口时间变化不超过 1.19×10⁻¹⁵ s，位置变化不超过 8.52×10⁻¹¹ m，速度变化不超过 0.00263 m/s。另两工况只有参考积分细化。

[有限圆杆扫描](../../../../research/rf_drive_scan/run.py)按各工况的原母群和正向出口事件给出 `population`、`arrivals` 和加权 `transmission`。同一粒子多次通过只计一次。参考对照核对实际记录的每步电压。非零 RF 还须覆盖正负峰值，按半个最大步长允许离散采样与峰顶的相位差，仅过零点不够。另要求每粒子恰好一次，`time_error_s` 为最大绝对差，`time_bias_s` 和 `time_sigma_s` 为原生减参考的加权均值和总体标准差。

指定 `compare_reference=True` 时，在同一份原生采样场上用[公共三维积分](../../tracing/README.md#选择追踪算法)对照三组工况。2 ns 与 0.5 ns 两档参考步长上限在原生采样时刻的位置最大差为 2.51×10⁻¹³ m。细档与 SIMION 的最大位置差为 1.78×10⁻¹¹ m，最大速度差为 3.25×10⁻⁵ m/s。两者共用场样本，未独立核实圆杆端场精度。
