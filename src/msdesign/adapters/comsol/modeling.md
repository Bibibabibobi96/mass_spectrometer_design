# 建域、网格、求场与读回

## 几何改动

[run_geometry](geometry.py) 组织建模或重开，返回发布目录与已核对的几何摘要。`projection` 接收安装后的电极集合，`ideal_grids` 单列有限栅面。`geometry_batch` 只准备原生命令，与 `verify_geometry` 使用同一投影。[GeometryRun.java](GeometryRun.java) 在局部坐标构造子形体，依次旋转、平移，在最终特征上建选择。

| 输入 | 表达与限制 |
|---|---|
| 盒、圆柱、椭圆柱、圆锥台 | 直接构造。并、差、交支持逐层嵌套，每个子件可独立定位 |
| 拉伸、绕轴旋转 | [工作平面](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.143.html)内用直线、[二次](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.127.html)或[三次 Bézier](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.078.html)围成截面。圆弧分成不超过四分之一周的有理二次段，样条等价分段。单段圆截面螺旋用 [Helix](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.092.html)，核旋向、起点和垂直切线的端面 |
| 凸多面体、更高次曲线或其他扫掠 | 原生路径不支持时在启动前停止。经核实可显式传 `placed_steps={(实例, 实体): 单件路径}`，该实体已在装配坐标中，不再变换。其他实体仍用原生构造 |
| 固定外部实体 | `sources={(来源, 版本, 成员): 单件路径}` 给出局部坐标中的单实体 STEP，仍施加设计位姿。多实体总装先按成员提取。导入前核许可、来源、单位和坐标。按[导入设置](https://doc.comsol.com/6.4/doc/com.comsol.help.llse/llse_ug_ref.7.21.html)关闭自动修复、填孔与简化，投影后文件变更即拒绝 |
| 理想栅 | 在独立工作平面建立圆或矩形的面选择，不增加实体域。实际施加电势与通过条件另验 |

保留原生 `geometry.mph`，将定义摘要放在几何节点注释中，模型树保留原生名称。只把核对所需的定义摘要、单位、包络、顶点、体积、栅面面积及选择映射提取到 `geometry.json`。实体与组用带长度的实例名前缀区分。重开时核对定义摘要、长度单位、各实体唯一域、组的全部域和独立面号。域号、面号只对本次建模有效。摘要仅用于辨别输入，不证明孔未堵或物理条件已绑定。

解析体和凸多面体的包络与体积按设计计算。其他实体按「实例、实体」提供 `measurements`，已有安装后实体时直接用 [measure_solid](../cadquery/README.md#查询复杂实体) 构造 `{k: measure_solid(s) for k, s in solids.items()}`。只给 `(上下界_m, 体积_m3)` 时曲面类型未知。精确导入缺参考即停止。其他缺项进入 `unchecked_volumes`。体积和栅面面积的 0.5% 相对容差只用于[离散测量](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.047.html)。

新建必须取得完成标记，冷重开另须一次加载标记。只改变核对条件时用 `verify_geometry` 读已有摘要。旧摘要缺少明确的内核包络字段、必要顶点或边线时，须按原生读取规则重开工作副本，不得用参考值补写测量。

### 哪个包络能用

1. **先查每件，再查总装。** 原生 JSON 的 `kernel_bounds_m` 仅表示内核外接框。核对它能覆盖独立参考，并核总包络与各件并包络一致。内核包络可能包含曲线控制点或额外余量，不能直接扣掉一个固定值。样条仍按局部极值等价切分。
2. **按形面决定能否查边线。** 解析基本体、同形通孔、平面栅和已证实每个面均有直母线的实体，按最终选区从 [GeomInfo](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.008.html) 取各边参数范围、坐标与一阶导数。保留端点，对各坐标导数变号区间二分求极值，逐件与独立参考核对，默认绝对容差 10 nm。数值搜索不保证找到任意复杂曲线的全部极值。边线缺失、尺寸冲突均停止，不能改用显示采样放行。安装后 STEP 对应 `ConvexPolyhedron` 时，自动取设计凸包体积、安装顶点和边线依据。用最终点选择和 [`getVertexCoord()`](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/api/com/comsol/model/GeomInfo.html) 逐点核实，顶点与边线的极值须一致，取实测顶点范围。
3. **面内也可能有极值。** 螺旋灯丝等不满足边线条件的实体，先用内核包络核对。只有独立参考和本次用途允许的精度均明确时才可事先指定 `sample_atol_m={(实例, 实体): 允许的偏差}`，单列 `sample_bounds_m`。采样件只有在其整个内核包络落入其他已核实实体或栅面的总包络内时，才不影响总包络确认。禁止以显示采样证明精确间隙。
4. **读取核对结果。** `edge_bounds_m` 保留逐件边线结果，栅面名称带 `grid/` 前缀。只有 `bounds_checked` 为真时，返回的 `bounds_m` 才给出核实后的总范围，否则为 `None`。包络交叠只用于筛选可能干涉的对象，最小间隙另做实体测距。

COMSOL 6.4.0.293 已重开核对 OA 共轴示例、MR 正侧轮廓、EI、单组与倾斜双组 RF、原生及 STEP 灯丝枪和九件造型对照。EI 圆周显示采样向内偏约 0.988 µm，未旋转时也出现。该极板已用原模型边线核实，并通过重新建模与冷重开。补测中相隔 1 µm 的两块平行极板按内核包络会交叠 4 µm，边线间距和独立实体测距均为 1 µm。斜圆栅的单侧包络还曾外扩约 471 µm，整机总范围却未变。

**STEP 的容差与尺寸。** COMSOL 6.4.0.293 的 CAD 内核在导入后会保留带容差的边和顶点。[绝对导入容差和最小化容差](https://doc.comsol.com/6.4/doc/com.comsol.help.design/design_ug_function.5.24.html)作用不同。前者供指定的简化、修复操作使用，不能指定外接框的余量。按原形导入时显式关闭改形与最小化容差。即使为诊断打开后者，也不能按外接框验收尺寸。

同一四面体顶点的 y 上界为 4 mm，原始外接框为 4.0025 mm。导入容差设为 1 nm 仍然如此。几何单位在 m、cm、mm、µm 间切换不改变物理余量。只开最小化容差，单侧余量变为 0.55 µm。保持原设置，导入后缩放 0.1、1、10 倍，单侧余量分别为 0.25、2.5、25 µm。这证明余量随导入实体变换。本例可按相同缩放倍数复现，不足以推导其他实体的内核公式。适配器使用实测顶点和边线，新建与重开均得到 x 为 60–64 mm，y、z 均为 0–4 mm。

## 网格与场

[实体电极求解](drive.py)在 `mesh_level` 与 `accuracy=FieldAccuracy(...)` 中明确选一项。后者对整域和全部局部体要求取严，用一个 [Size Expression](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_mesh.49.101.html) 控制同一个自由四面体网格。表达式按米求值，采样间隔取最小目标的一半，窗口向外补一格供采样。这个间隔只控制尺寸函数的采样，细长域先估算采样网格开销。

原生序列必须先全局大小、再尺寸表达式、最后唯一的自由四面体。关闭自动网格时可能已生成填满真空域的四面体节点，后加的表达式虽可见却不起作用。建网与重开均查顺序、激活状态和参数。`mesh_edges_m` 先报整域，再按 `volume_limits` 的区域顺序报重心落入区内的四面体数和最长棱长。局部重叠各自计数，不能相加。重心统计不能证明相交单元、表面或场误差均达标。

6.4.0.293 的双四极杆小例已验证局部目标从 0.35 mm 收紧至 0.15 mm 时，区内四面体从 868 个增至 11179 个，最长棱从 0.463 mm 减至 0.232 mm。重开控制重放模型在桌面核对时，采样间隔 0.000175 m 在窄输入框显示为 0.00018。此类差异须查完整值与独立读回，不能按显示位数重写模型。

平板采用原生 [Free Space](https://doc.comsol.com/6.4/doc/com.comsol.help.acdc/acdc_ug_electric_fields.07.004.html) 覆盖真空域，相对介电常数由该物理节点确定为 1，禁止另建未参与方程的同值材料。平板模型在全局参数中提供尺寸和两端电压，几何、选择和电势节点引用实际表达式。重开时须检查电势节点启用、表达式与原生面选择，网格等级取自[实际网格序列](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/api/com/comsol/model/MeshSequence.html)。40 V、10 mm 平板已在桌面核对全局参数、几何引用、面 1 和 6 的电势节点、真空域及稳态研究。保存前后均为 7 级、383 个四面体，三个内点的轴向电场约 4000 V/m。

读回尺寸先显式指定目标单位。旧仓 COMSOL 6.4 复核中，5 mm 和 0.005 m 应判为同一设定。另一次试验发现保存模型中已有嵌入的插值数据，换文件名后旧载荷仍需单独处理。应在工作副本确认来源、更新并在已知点重新求值，不能仅核对路径。求解成功后若只在后处理失败，优先保留已求解模型，从该解恢复提取。[旧仓读回与恢复实证](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/tools/COMSOL_API.md#L407)

出现极小单元或内存突然上涨时，先找短边、重合面、狭缝、薄域和局部 Size 选区。几何缩放要让局部细化区跟随。Size 是划分目标，不能保证实际最长棱不超出目标。记录实际单元数、质量和关键区域覆盖。把误差目标放在孔边、端部、转折区、共同采样点和所关心的事件上。

[平板请求与读回](plate.py)使用 [PlateRun.java](PlateRun.java)，核对边界、尺寸、三处采样位置与网格。平板问题沿 x 由左至右，侧壁绝缘。由[平板研究](../../../../research/comsol_particles/plate_evidence.py)将读回量与[公共解析解](../../fields/plates.py)对照，分别核电势和三个场分量。重开时查保存的解、网格和采样，再核日志有无再次求解。若只有几何或参数节点，不能认定已保存解。对近机器精度的线性题不拟合收敛阶。

- **COMSOL 6.4.0.293**　[平板读回](../../../../research/comsol_particles/plate_evidence.py)核对 MPH 摘要、求解日志、采样与网格。1088 和 49284 四面体的电势误差分别为 2.84×10⁻¹⁴ 和 9.59×10⁻¹³ V，场误差 5.09×10⁻¹¹ 和 2.15×10⁻¹⁰ V/m。异目录重开没有再求解。线性题不能据此估收敛阶。

[旧仓几何与网格排错经验](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/tools/COMSOL_DEBUGGING.md#网格故障)
