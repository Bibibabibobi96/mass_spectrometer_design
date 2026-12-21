# 极数改变时比较什么

## 单阶与混合场

在无电荷、均匀介质、轴向不变且包含原点的真空内，电势满足二维拉普拉斯方程。角向的周期解为 cos(kθ)、sin(kθ)，径向正则解为 rᵏ，舍去奇异项及对数项。常数只改变这里的电势参考。令 w=(x+iy)/R，角度 α 为正瓣转角，单项为 V(t) Re[exp(−ikα)wᵏ]。求导得 D=k V(t) exp(−ikα) w^(k−1)/R，局部电场为 (−Re D, Im D, 0)。前两项分量以 V/m 表示。各项按同一时钟线性相加，最后按安装位姿旋转矢量。有限实体及段间不满足此假设。

[MultipoleField](../../../fields/multipole.py) 单项直接给阶次、半径、轴向区间和驱动。混合场用 additional 增加 Harmonic，在同一半径和坐标下令 α=π/(2k) 即得到正弦分量。转角与 RF 相位独立。单项单位响应和下述有效势不可直接用于混合场。

## 高频近似

理想二维 $2n$ 极场取峰值电势 $\varphi_0=A(r/r_0)^n\cos(n\theta)$。梯度给出峰值场 $E_0=nA(r/r_0)^{n-1}/r_0$。在微运动幅度远小于场变化尺度、射频比慢运动快得多时，周期平均的有效势能为

$$
U_\mathrm{eff}=\frac{Q^2 E_0^2}{4m\Omega^2}.
$$

于是四、六、八极杆分别呈 $r^2,r^4,r^6$ 依赖。高阶杆中心约束较平、边缘梯度大。相同电压下还要看极数带来的系数和实际有效半径。比较时声明固定的是内切半径、电压还是有效势阱深度。

取 $\varphi=A\operatorname{Re}\{[(x+iy)/r_0]^n\}$ 的负梯度时，幂次作用于复数整体。单位响应由 [MultipoleField](../../../fields/multipole.py) 在实际安装坐标求得。射频周期内慢变量近似固定时，快速度振幅为 $|Q|E_0/(m\Omega)$，对动能取周期均值得上式。径向力为 $-(2n-2)U_\mathrm{eff}/r$，在轴上按极限取零。

[effective_energy_j 和 effective_force_n](../effective.py) 只接受单一恒幅、恒频、无关断的正弦或余弦载波，使用单极峰值。微运动小量与时间尺度分离仍需研究者给依据。结果分别为 J 和 N，不实现电场查询接口，不叠加到同一射频的瞬时追踪。淬灭、扫频、触发相位、碰撞和端场问题用实际驱动与逐时运动。

圆杆谐波、有限端部和大幅度微运动会改变结果。靠近边缘应回到真实瞬时场，逐相位检查损失。这里没有为六极或八极结构授予数值验证结论。[旧仓高阶推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/rf_multipole/docs/theory/higher_multipoles.md)
