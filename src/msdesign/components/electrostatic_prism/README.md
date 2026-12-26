# 静电棱镜

安装基准 `negative_z` 和 `positive_z` 与对应斜面的中心、宽度方向和有向法线一致。轨迹穿面次序不由安装名推定。

[RightAnglePrism](wedge.py) 包含一对同电势三角电极和矩形屏蔽框。尖端在局部原点，底边在 $y=-H$，两角为 $z=\pm H$。两板与两侧屏蔽框共用 x 向净开口 `gap_m`，每侧板厚和框厚分别用 `plate_thickness_m`、`shield_thickness_m` 调节。`negative_z` 和 `positive_z` 是两道有限斜面的理想参考面，法线 z 分量均为正，入射和出射随穿越方向确定。P1 和 P2 是两个安装实例，各自只暴露三角板的 `bias`。屏蔽框和桥接同属 `grounded_shield`，接本地 0 V，随所在平台浮动。

## 矩形框与桥接

框与三角板的外包矩形同心，中心为 $(y,z)=(-H/2,0)$。以 `shield_gap_m` 设三条边的法向净距 $c$，以 `frame_width_m` 设 y 向最小框边宽 $w$。z 向边宽 $w_z$ 默认随 $w$ 变化，另给 `frame_z_width_m` 时独立。斜边沿法向外移 $c$，三角孔尖端移到 $y=\sqrt{2}c$，底边移到 $y=-H-c$。框外半高为 $H/2+\sqrt{2}c+w$，外半宽为 $H+(1+\sqrt{2})c+w_z$。改变净距或框宽不移动三角板和参考面。

桥接跨过 x 向开口，宽度沿 y 从两端向内量。`start_bridge_m` 位于低 y 端，范围 $[0,w+(\sqrt{2}-1)c]$。`end_bridge_m` 位于高 y 端，范围 $[0,w]$。默认两端为零，分成两片同组框。任一端宽度大于零时形成一个连通框。装配后还须检查相邻镜、条带及入射通道的净空。旧十字框、安装脚等工程轮廓没有随新设计重建，原场解不能直接沿用。

## 无背景梯度时的 90° 硬边界

以 +z 向 +y 为正角。设入射、出射角分别为 $\alpha,\beta$，$W=m(v_y^2+v_z^2)/(2|q|)$，势垒 $U=\mathrm{sgn}(q)(\phi_\mathrm{in}-\phi_\mathrm{out})$。入射斜面向内法向沿 $(-1,1)$，出射斜面向外法向沿 $(1,1)$，写作 $(y,z)$ 分量。前者是后者的切向。第一面通过后，这一方向的动能每电荷量由 $W(1-\sin 2\alpha)/2$ 减去 $U$，第二面保留该分量，外部总动能恢复。故

$$
U=\tfrac12 W(\sin 2\beta-\sin 2\alpha)
 = W\cos(\alpha+\beta)\sin(\beta-\alpha).
$$

`required_barrier_v` 返回有符号势垒，换回实际电压时再乘电荷符号。`exit_angle_rad` 解正向支，两角绝对值均小于 45°。触及临界、法向能量不足或几何上走底边时不能套用。4000 V、4° 到 1.8° 约需 −153 V 有效势垒。已用正负电荷各自的两次电势阶跃核对。该关系不保证实际穿过两个斜面，也不能替代有端场的整机标定。

`transit` 从局部上游点沿入射速度求第一面交点，按法向动能变化折射，再沿内部速度求第二面交点并反向施加势阶。每段时间为 $-\mathbf n\cdot(\mathbf r-\mathbf r_f)/(\mathbf n\cdot\mathbf v)$。两落点须严格在三角边及板间开口内。棱边、切向、穿不过势垒和走底边均不能当作出射。返回两个位置、接近时间、内部时间和出射速度。反向安装先变换到局部正向。拒绝透射不能代替实际实体碰撞归属。

硬边界近似中，镜背景场在棱镜内仍可有梯度。以实际斜边的法向和交点施加[理想电势阶跃](../../physics/README.md#从电势到速度)，沿途仍积分镜背景。同一参考电势下只取穿越的常势区增量。禁止以质心代替边界，或把含镜场区整段拼成直线。当前公共追踪可处理平面阶跃，尚未验证真实棱镜边缘或曲线条带。[旧仓的含镜背景推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/injection_prism_source_and_calibration.md#L169)
