# 开放路径平行镜双条带 MR-TOF

目标是在 z 向快速往返、y 向慢漂移后返回探测区，同时限制 x 向发散与时间展宽。本文采用研究模型，未复原商业仪器的完整工程尺寸。中心轨迹只用于选工作点。

装配基准 `drift` 位于分析器名义漂移起点，局部正 Z 指向分析器正 Y。沿该方向对准上游出口不规定镜面上的折返位置。条带延长和单侧镜片调整都不移动这个基准。

## 修改并交付分析器

`AnalyzerDesign` 保留双镜和两组理论轮廓、工程选择及供电关系。未给 `negative` 时负侧跟随正侧。单侧改片用 `edit_plate` 显式解除两侧共同设计，保留对侧原定义。镜组接线是否共用单独确定，不能随几何解除对称而擅改。`StripeCut` 选 `thickness_m` 固定含开口的总厚度，单侧剩余厚度为总厚度与开口之差的一半。也可改给 `plate_thickness_m` 固定单侧厚度，总厚随开口改变。两者只填一项。开口由共同尺寸和 `AffineLength` 联动或直接指定。外、内两组分别按[条带实体规则](../../../components/stripe_corrector/README.md#实体)设置平切延长和桥宽。用 `AnalyzerDesign.widths_m(y)` 查两组实际通道，可越过名义折返点。

`DualStripeAnalyzer` 两条轮廓各自接受实际尺寸或 `NormalizedProfile`。设计时按完整参数曲线核对内外条带次序及中面、名义镜入口两侧净空，延长后再核对实际轮廓。起终点合格不能保证中段或延长段没有相交。单片偏移、倾斜后，还要按安装后的实体检查干涉。

下面以保留基准驱动和历史的私有记录为输入。正侧第三片按稳定键 `b` 选取，首片是屏蔽片。若上游几何有其他联动，先决定是否解除，再改独立输入。

```python
from dataclasses import replace
from msdesign.assemblies.assembly import geometry_only
from msdesign.model_io import open_model, save_model, save_package

local = open_model("MR-shielded.msd.json")
device = local.items["design"]
pair = device.extract("analyzer")
width, length = dict(pair.optics.mirror.plates)["b"].slot_m
pair = pair.edit_plate("positive", "b", slot_m=(width + .001, length))
pair = replace(pair, common_opening_m=pair.common_opening_m + .001)
new = device.with_part("analyzer", pair)
save_package("MR-mechanical.msd.zip", geometry_only(new))
save_package("MR-wired.msd.zip", new)
save_model("revision.msd.json", local.updated(design=new, revision="widened-1"))
```

[工程重建](../../../../../research/compact_mr/geometry.py)按原尺寸恢复两副七片镜、四条带和两对棱镜。独立重开验证正侧 B 槽由 30 改为 31 mm，负侧仍为 30 mm。四条带净开口从 4 改为 5 mm，总厚度保持 24 mm。原始样条结点和控制点未变，旧版 22 个 STEP 实体的核对仅适用于当时无框模型。工作条件保留为原设计的历史依据，不代表改后性能。

当前示例名义折返位置 340 mm，原样条覆盖 0 至 390 mm。低 y 端沿原方程延长 2 mm，低、高端分别留 2、5 mm 桥，通道为 0 < y < 385 mm。需要越过 0 时再加长或减小起端桥宽。两对棱镜各增加两个无桥矩形屏蔽框，共 26 个实体。支架、源与探测器不在此模型内。几何着色偏压不能充当工作电压。

## 从哪个物理量开始

工作点依次使用 OA 焦点、镜面、漂移周期、P1、P2、条带和探测器。只改下游时优先保留已证实独立的前段。读出某级结果与能够继续下一级分别判断。多候选中断恢复有替身验证，变压后的新条带场待验。

| 要改变或判断的量 | 直接进入 | 前置条件 |
|---|---|---|
| 按参考粒子返回开门 | [return_control](../../models/return_detection.py) | 原始 ID、指定面及方向、从出生起第 n 次有效穿面、含截止时刻的观测、信息延迟和指令后延迟。截止仍未返回且覆盖已知时无触发，提前截断或缺证据时拒绝。门电压由实际部件给出 |
| 轴向周期、等时性 | [反射镜](../../models/mirror_period.md) | 入口能量、镜场和转向范围 |
| 慢能量、注入角、周期比 K | [漂移](../../models/isochronous_drift.md) | 已确定的快周期和目标支路 |
| P1、P2 电压 | [棱镜](../../models/prism_injection.md) | 入射参考粒子、场代次和有向面 |
| 慢转向和返回相位 | [双条带](../../models/stripe_comparison.md) | 同工况棱镜出口和配套场 |
| 到达斜率、有效命中 | [探测器](../../models/return_detection.md) | 同一返回分支、覆盖和碰撞证据 |
| 周期响应与动态孔径 | [逐次截面的局部运动](../../../analysis/theory.md#逐次截面的局部运动) · [接受图](../../../analysis/theory.md#任务结果与接受图) | 同向截面、状态尺度和真实穿越序列，有限振幅另用入口坐标与网格权重 |
| 多变量校正 | [coupled_step](../../../compute/dual_stripe_mr_tof/tuning.py) | 同一次基准、列明的输出容差、联动后的独立变量和物理限值 |

## 从候选到实测

先用单镜、漂移及棱镜的局部反求给初值。每次改变电压、尺寸或时序，固定其他条件检查上游影响。已证明独立才能沿用旧段。影响超过对应容差时，把受影响的残差一并纳入。按 `point` 和 `residuals` 的插入顺序分别排列响应列和行，`response` 给出整步、半步的物理偏导。输入只列可调轴，固定轴不进拟合。取所有物理界与本步允许范围的交集，不能用灵敏度直接跨越控制切换或转向支路。

解 $\min_{\ell\le x+\Delta x\le u}\|(r+M\Delta x)/\tau\|_2$。尺度作用于列，容差 $\tau$ 作用于行。输出保留轴名、秩、奇异值、触界项、两档预测与受限试算步。已达标、退秩、无改善、两档不相符、最差归一化误差变大或已合格项失守时都不给自动候选。`tradeoff` 交研究者取舍。即使有 `proposal` 也要重新算实际几何、场、路径和残差，再决定是否采纳。搜索历史与实际计算分开。中断后先恢复有证据的测量，算法版本变化只允许复核原始证据，不能把旧测量直接作为新方法的结果。

## 科学数据与显示

用原始身份和实验时钟关联设计实例、轨迹、截面和检测结果。`PeriodBand` 的样本自带能量，`FrozenSection` 随 y 保存局部量，`FastPass` 保留粒子 ID、再入时刻和逐次状态。叠加时带上同一试次、坐标系、通过序号、面及方向，按需要关联已取得的场与接触证据。图层和未来 GUI 不推断未记录的电极、相位或母群。位置应先变换到同一坐标系，不得用绘图点重算物理事件。

## 安装和理论边界

[DualStripeAnalyzer](geometry.py) 保存一个平面无栅镜设计、两镜实际入口的正半间距、纵向中心、正侧外内两组理论轮廓和名义漂移长度。平行镜绕 y 轴旋转半周安装到另一侧。`widths_m(y)` 检查所求截面的四个区间不重叠且位于镜间，再按外、内顺序给出每组单程总宽。相同 y 下另一侧的对称复制在这里计一次。旧图中的 set_1 对应外组，set_2 对应内组。改变一条边只替换所在轮廓。

`DualStripeAnalyzer.build_assembly(outer=..., inner=..., share_mirror_supplies=...)` 必须另给正侧两个实物设计，镜组是否共用供电必须明确。负侧条带与对应正侧同供电。可将返回的分析器、两个独立棱镜与探测器按各自位姿安装到同一装配中。不得从这份分析器结构推定棱镜屏蔽、源、终止条件或镜内场。改变接线和镜倾角后需重新判断对称性及宽度。

## 几何和数值证据

旧仓 asset-0211 的理论轮廓有三条各含 24 个控制点的样条。每条等价分为 11 个三次 Bézier 段，每段取 101 个参数点对照，最大坐标距离小于 1.7×10⁻¹⁶ m。两条正侧轮廓按 24 mm 厚度拉伸后通过 STEP 读回，COMSOL 按极值拆分后，两条闭合轮廓分别用 16、28 条边，建域和重开均通过。SIMION 采用 1 µm 弦偏差和 0.5、1、0.25 mm 三轴格距。在中截面 389 个内部纵向位置逐点比较两组编号，仅一个节点与参数曲线判定不同，其纵向固定时的高度差约 0.321 µm。该对照未覆盖狭缝、镜像或完整镜组。

已用两组正侧理论边沿和端点连线封闭截面，按外部指定的 24 mm 厚度沿 x 拉伸并重读 STEP。这里只验证样条传递与成型。理论边沿不包含厚度、槽口和端部结构。旧工程件的槽口两端留桥，不能把理论轮廓的拉伸体或贯通槽替代[历史精确工程实体](https://github.com/Bibibabibobi96/mass_spectrometry/commit/235a54283209d7fa9ac63ca07f2dff3b6da4af08)。

历史轴场和完整模型的两种慢漂移计算见[固定工况复核](../../../../../research/compact_mr/README.md#固定工况的理论复核)。

另把两副七片堆叠、四条带和两对棱镜按同一坐标安装，示例以直线封端，槽长范围 2 至 385 mm。22 个实体导出 STEP 后重读通过，未包括接地框、探测器和源。此例不代表旧工程端部，也没有新的原生求场证据。

## 坐标与缩尺

同相返回的全周期为 $T_0$，按参考速度计的等效长度 $W=v_z T_0/2$。任意两次异向穿越间隔未必是 $T_0/2$。几何比 $s>0$、电势差比 $\lambda>0$，质量电荷相同。对 $\mathbf r'=s\mathbf r$ 施加 $\phi'=\lambda\phi$，则 $\mathbf E'=(\lambda/s)\mathbf E$。代入 $m\ddot{\mathbf r}=q\mathbf E$ 得

$$
\mathbf v'=\sqrt\lambda\,\mathbf v,\quad \Delta t'=\frac{s}{\sqrt\lambda}\Delta t,\quad
J'=s\sqrt\lambda J,\quad K'=K .
$$

[electrostatic_scale](../../../physics/kinematics.py) 返回比值。绝对时间先减共同原点再缩放。独立静电粒子可各自保持出生时刻并缩放飞行年龄。若脉冲、RF 相位、磁场、气体、空间电荷、固定探测器尺寸、源分布、加工公差或最小间隙改变了问题，须重新推导或按工程再设计比较。数学相似、同一场的坐标变换、两套独立求场和实际小型化分别报告。

[几何实现](geometry.py)按共同原点缩放设计，其他点用 `scale_points` 保持同一中心。若边沿在以缩放中心为原点的坐标系中写为多项式 $z(y)=\sum a_k y^k$，则 $z'(y')=s z(y'/s)$，第 k 项系数乘 $s^{1-k}$，不可把所有系数都乘 s。对源、有效面、区域原点和碰撞实体应用同一变换。缩尺后的格距与步长要分开核对。

[周期约定](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/index.md#L52) · [Grinfeld 等的等时漂移模型](https://doi.org/10.1016/j.nima.2023.169017)

## 原尺寸与 0.6 倍缩尺的成对证据

Windows / Python 3.11 留存轨迹按出生 ID 对齐，误差为对应样本最大绝对差。缩尺可制造性未评估。

- **MR**　固定 0853 请求、0211 条件和 0156 装配。围绕实验原点将空间量（含源位置、有效尺寸、网格间距及碰撞几何）乘 0.6，电势与初速不变。复用同一无量纲场，未独立重解整机。P1、P2、条带各匹配 147、777、777 条事件。相对原尺寸，4 ns 上限时 TOF 比偏离 0.6 最多 4.22×10⁻⁷，归一化位置差 19.95 µm，速度差 2.76 m/s。缩尺改为 2.4 ns 后分别为 3.04×10⁻⁸、3.71 µm、0.179 m/s 以内。两尺寸三条链均能从已核代次的 P1 读到末端。相似性不能证明区域接缝在任意离轴轨迹上都合格。
