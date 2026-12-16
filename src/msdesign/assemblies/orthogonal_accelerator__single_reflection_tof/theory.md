# 从源相空间到探测器

选择 OA 出口或明确的参考焦面。该面以前的时间记为 $T_a$，之后的漂移和反射为 $T_r$，两段不能重复计算同一段漂移。以共同触发为零点，把出生坐标 $u$ 引起的能量变化 $W(u)$ 带入一维近似，

$$
\frac{dT}{du}=\frac{dT_a}{du}+\frac{\partial T_r}{\partial W}\frac{dW}{du}.
$$

入口角、路径或到达相位也变化时加入相应导数。独立镜面对能量的一阶导数为零，不能抵消非零的上游时间斜率。若各项仅经 W 耦合，二阶还包括 $T_r''(W)(W')^2+T_r'(W)W''$。比较前说明年龄或共同触发延迟。改变出生时间时两者导数也不同。

## 用完整传播核对

`arrival_slope` 固定出生时间，分别扰动出生 z 或轴向速度。对基线、正负全步和半步取共同 ID，核对经过的场段与转向顺序。用稳定 ID 比较两档中心差分，分别得到 s/m、s²/m。若初速与位置相关，将两偏导沿实际相关方向组合。报告每次到达数、丢失和分支改变者。跨分支的差分不代表局部导数。

[旧仓焦面与时基推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/single_reflection_oa_tof/docs/theory/source_to_detector_phase_space_framework.md#L50)
