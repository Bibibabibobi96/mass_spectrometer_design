# 从源相空间到探测器

选择 OA 出口或明确的参考焦面。该面以前的时间记为 $T_a$，之后的漂移和反射为 $T_r$，两段不能重复计算同一段漂移。以共同触发为零点，把出生坐标 $u$ 引起的能量变化 $W(u)$ 带入一维近似，

$$
\frac{dT}{du}=\frac{dT_a}{du}+\frac{\partial T_r}{\partial W}\frac{dW}{du}.
$$

入口角、路径或到达相位也变化时加入相应导数。独立镜面对能量的一阶导数为零，不能抵消非零的上游时间斜率。若各项仅经 W 耦合，二阶还包括 $T_r''(W)(W')^2+T_r'(W)W''$。比较前说明年龄或共同触发延迟。改变出生时间时两者导数也不同。

## 用完整传播核对

`arrival_slope` 固定出生时间，每次选择扰动出生 z 或轴向速度。按基准、负全步、正全步、负半步、正半步的顺序比较，分别得到 s/m 或 s²/m。若初速与位置相关，将两偏导沿实际相关方向组合。

传入 `base_trace` 时先核对基准的轴向条件和原始出生，匹配后只算四个扰动。工况不符、已知记录不完整或同一粒子的指定事件重复时停止斜率计算，不自动重飞。每次扰动用自己的出生版本核对事件。

`arrivals_per_run` 和 `unobserved_ids_per_run` 按上述顺序给出到达数和未观测到目标事件的 ID。未观测到的原因另看终态。五次追踪须用同一方法。五次均到达者为 `common_ids`，其中场段与转向顺序保持一致者为 `stable_ids`。仅对后者报告两档中心差分。两组 ID 的差集指出路径发生变化的粒子，不能据此判损或断言导数不存在。

[旧仓焦面与时基推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/single_reflection_oa_tof/docs/theory/source_to_detector_phase_space_framework.md#L50)
