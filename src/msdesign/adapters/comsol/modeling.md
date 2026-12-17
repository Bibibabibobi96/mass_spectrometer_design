# 建域、网格、求场与读回

## 几何改动

[projection](geometry.py) 接收安装后的电极集合，`ideal_grids` 单列有限栅面。`geometry_run` 与 `verify_geometry` 使用同一投影。[GeometryRun.java](GeometryRun.java) 在局部坐标构造子形体，依次旋转、平移，在最终特征上建选择。

| 输入 | 表达与限制 |
|---|---|
| 盒、圆柱、椭圆柱、圆锥台 | 直接构造。并、差、交支持逐层嵌套，每个子件可独立定位 |
| 拉伸、绕轴旋转 | [工作平面](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.143.html)内用直线、[二次](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.127.html)或[三次 Bézier](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.078.html)围成截面。圆弧分成不超过四分之一周的有理二次段，样条等价分段。单段圆截面螺旋用 [Helix](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.092.html)，核旋向、起点和垂直切线的端面 |
| 凸多面体、更高次曲线或其他扫掠 | 原生路径不支持时在启动前停止。经核实可显式传 `placed_steps={(实例, 实体): 单件路径}`，该实体已在装配坐标中，不再变换。其他实体仍用原生构造 |
| 固定外部实体 | `sources={(来源, 版本, 成员): 单件路径}` 给出局部坐标中的单实体 STEP，仍施加设计位姿。多实体总装先按成员提取。导入前核许可、来源、单位和坐标。按[导入设置](https://doc.comsol.com/6.4/doc/com.comsol.help.llse/llse_ug_ref.7.21.html)关闭自动修复、填孔与简化，投影后文件变更即拒绝 |
| 理想栅 | 在独立工作平面建立圆或矩形的面选择，不增加实体域。实际施加电势与通过条件另验 |

保留原生 `geometry.mph`，只把核对所需的单位、包络、体积、栅面面积及选择映射提取到 `geometry.json`。实体与组用带长度的实例名前缀区分。重开时核对定义摘要、长度单位、各实体唯一域、组的全部域和独立面号。域号、面号只对本次建模有效。摘要仅用于辨别输入，不证明孔未堵或物理条件已绑定。

解析体积和包络直接由定义求得。其他形体用 `measurements={(实例, 实体): (安装后上下界_m, 体积_m3)}` 传入独立实测参考，精确导入无参考时停止。其余缺项列入 `unchecked_volumes`，整体外包络缺依据时 `bounds_checked` 为假。体积与栅面面积按 0.5% 相对容差比较，仅用于这些[基于三角网格的测量](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_geom.48.047.html)。

核对形体时先查部件位置，再查组和选区。单看总包络会漏掉内部错位。新建必须取得完成标记，冷重开另须一次加载标记。只改变核对条件时，对已有摘要重新调用 `verify_geometry`，无需再次启动商业软件。

- 默认从每个最终特征的唯一[几何对象](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_api_general.47.35.html)读取内核包络，与独立参考比较。再核所有对象的并包络与总包络。样条按局部极值等价切分，防止把控制点误当成形体最外点。MR 实例曾因此多出约 0.329 mm。
- 曲面、修剪与导入可能使内核包络偏大。只有独立参考和本次用途允许的精度均明确时，才对指定实体传 `sample_atol_m={(实例, 实体): 允许的偏差}`。仍查内核覆盖及总体一致性，另以实际域的采样包络比较。返回的 `sample_bounds_m` 标出这些实体。总包络与独立参考不符时 `bounds_checked` 保持假。不得据此宣称精确外形已确认。
- 显示采样可能遗漏圆周极值。旋转安装的 EI 极板曾相差 0.988 µm。重开副本用 `edgeParamRange` 和 `edgeX` 查真实边线，确认内外半径为 2 和 5 mm。检查未通过时保留原判定，按用途补查边线或截面，不能自动放宽容差。

COMSOL 6.4.0.293 已实测 OA 整机示例、MR 正侧轮廓、EI、单组与倾斜双组 RF、原生及 STEP 灯丝枪和九件造型对照。八组均已建域并重开，逐件核对域、组、面与体积。九件对照中 STEP 棱镜使内核总包络多出 2.5 µm，该组仅确认逐件参考和指定的采样范围。

## 网格与场

读回尺寸先显式指定目标单位。旧仓 COMSOL 6.4 复核中，5 mm 和 0.005 m 应判为同一设定。另一次试验发现保存模型中已有嵌入的插值数据，换文件名后旧载荷仍需单独处理。应在工作副本确认来源、更新并在已知点重新求值，不能仅核对路径。求解成功后若只在后处理失败，优先保留已求解模型，从该解恢复提取。[旧仓读回与恢复实证](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/tools/COMSOL_API.md#L407)

出现极小单元或内存突然上涨时，先找短边、重合面、狭缝、薄域和局部 Size 选区。几何缩放要让局部细化区跟随。最大单元尺寸只给上界。记录实际单元数、质量和关键区域覆盖。把误差目标放在孔边、端部、转折区、共同采样点和所关心的事件上。

[平板请求与解析核对](plate.py)使用 [ModelRun.java](ModelRun.java)。平板问题沿 x 由左至右，侧壁绝缘。理想电势线性插值，场为左右电势差除以板间距。重开时查保存的解、网格和采样，再核日志有无再次求解。若只有几何或参数节点，不能认定已保存解。对近机器精度的线性题不拟合收敛阶。

- **COMSOL 6.4.0.293**　[平板读回](../../../../research/comsol_particles/plate_evidence.py)核对 MPH 摘要、求解日志、采样与网格。1088 和 49284 四面体的电势误差分别为 2.84×10⁻¹⁴ 和 9.59×10⁻¹³ V，场误差 5.09×10⁻¹¹ 和 2.15×10⁻¹⁰ V/m。异目录重开没有再求解。线性题不能据此估收敛阶。

[旧仓几何与网格排错经验](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/tools/COMSOL_DEBUGGING.md#网格故障)
