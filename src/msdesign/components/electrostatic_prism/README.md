# 静电棱镜

[RightAnglePrism](wedge.py) 是一对同电势三角电极。尖端在局部原点，底边在 $y=-H$，两角为 $z=\pm H$，两板跨 x 方向的开口相对。每板厚度单列。`negative_z` 和 `positive_z` 是两道有限斜面的理想参考面，法线 z 分量均为正，入射和出射随穿越方向确定。P1 和 P2 是两个安装实例，每个只暴露本地 `bias`。接地框、邻镜、实际穿面次序和联合调压由装配与计算决定。

## 无背景梯度时的 90° 硬边界

以 +z 向 +y 为正角。设入射、出射角分别为 $\alpha,\beta$，$W=m(v_y^2+v_z^2)/(2|q|)$，势垒 $U=\mathrm{sgn}(q)(\phi_\mathrm{in}-\phi_\mathrm{out})$。入射斜面向内法向沿 $(-1,1)$，出射斜面向外法向沿 $(1,1)$，写作 $(y,z)$ 分量。前者是后者的切向。第一面通过后，这一方向的动能每电荷量由 $W(1-\sin 2\alpha)/2$ 减去 $U$，第二面保留该分量，外部总动能恢复。故

$$
U=\tfrac12 W(\sin 2\beta-\sin 2\alpha)
 = W\cos(\alpha+\beta)\sin(\beta-\alpha).
$$

`required_barrier_v` 返回有符号势垒，换回实际电压时再乘电荷符号。`exit_angle_rad` 解正向支，两角绝对值均小于 45°。触及临界、法向能量不足或几何上走底边时不能套用。4000 V、4° 到 1.8° 约需 −153 V 有效势垒。已用正负电荷各自的两次电势阶跃核对。该关系不保证实际穿过两个斜面，也不能替代有端场的整机标定。

硬边界近似中，镜背景场在棱镜内仍可有梯度。以实际斜边的法向和交点施加[理想电势阶跃](../../physics/README.md#从电势到速度)，沿途仍积分镜背景。同一参考电势下只取穿越的常势区增量。禁止以质心代替边界，或把含镜场区整段拼成直线。当前公共追踪可处理平面阶跃，尚未验证真实棱镜边缘或曲线条带。[旧仓的含镜背景推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/injection_prism_source_and_calibration.md#L169)
