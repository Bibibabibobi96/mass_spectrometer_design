# 极数改变时比较什么

理想二维 $2n$ 极场取峰值电势 $\varphi_0=A(r/r_0)^n\cos(n\theta)$。梯度给出峰值场 $E_0=nA(r/r_0)^{n-1}/r_0$。在微运动幅度远小于场变化尺度、射频比慢运动快得多时，周期平均的有效势能为

$$
U_\mathrm{eff}=\frac{Q^2 E_0^2}{4m\Omega^2}.
$$

于是四、六、八极杆分别呈 $r^2,r^4,r^6$ 依赖。高阶杆中心约束较平、边缘梯度大。相同电压下还要看极数带来的系数和实际有效半径。比较时声明固定的是内切半径、电压还是有效势阱深度。

取 $\varphi=A\operatorname{Re}\{[(x+iy)/r_0]^n\}$ 的负梯度时，幂次作用于复数整体。单位响应由 [MultipoleField](../../../fields/multipole.py) 在实际安装坐标求得。射频周期内慢变量近似固定时，快速度振幅为 $|Q|E_0/(m\Omega)$，对动能取周期均值得上式。径向力为 $-(2n-2)U_\mathrm{eff}/r$，在轴上按极限取零。

[effective_energy_j 和 effective_force_n](../effective.py) 只接受单一恒幅、恒频、无关断的正弦或余弦载波，使用单极峰值。微运动小量与时间尺度分离仍需研究者给依据。结果分别为 J 和 N，不实现电场查询接口，不叠加到同一射频的瞬时追踪。淬灭、扫频、触发相位、碰撞和端场问题用实际驱动与逐时运动。

圆杆谐波、有限端部和大幅度微运动会改变结果。靠近边缘应回到真实瞬时场，逐相位检查损失。这里没有为六极或八极结构授予数值验证结论。[旧仓高阶推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/rf_multipole/docs/theory/higher_multipoles.md)
