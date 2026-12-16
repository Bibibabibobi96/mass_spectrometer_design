# 平行镜双条带的两个调节量

原倾斜镜方案中，镜收敛和条带对空间、时间的贡献不同。取消倾斜后，仅拟合慢转向位置可能留下时间展宽。要同时考虑快向作用量的变化及其能量导数。

## 硬边界响应

按 [stripe_drift](../drift.py) 的约化量约定，令 $E$ 为正轴向能量每单位电荷量，$V_i$ 为对应有符号势垒，$S_i(y)$ 是同电压物理条带的总路径宽度。非重叠硬边界下，各带对作用量及周期的系数为

$$
a_i=2(\sqrt{E-V_i}-\sqrt E)=\frac{-2V_i}{\sqrt{E-V_i}+\sqrt E},\qquad
b_i=\frac1{\sqrt{E-V_i}}-\frac1{\sqrt E}.
$$

分别求和 $S_i a_i$、$S_i b_i$。要求 $E>V_i$、宽度为正，设计时可正可负的是相对基线的变化量。基线也影响周期。两响应方向接近时反演病态，即使矩阵可逆也要检查电压和宽度敏感性。真实场重叠时积分合成电势，不能相加两条独立作用量。

## 从轨迹校正

[条带测量](../stripe.py)要求规定时间窗内唯一慢向转折，$v_y$ 从正变到非正。检查指定半周期和有向返回事件，不能把镜内 $v_z$ 反向当作漂移反转。将转向 y、相位处 y 的残差组成向量 $r$，用有限扰动估计局部响应 $J$。`stripe_correction` 对满秩响应求解 $J\Delta V=-r$，沿同一方向缩步到电压界内，只给一次校正建议。实际效果仍需复测。

[旧仓双条带形状反演与三维限制](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/dual_stripe_non_tilt_design.md)
