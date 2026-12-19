# 由漂移周期选择注入条件

在局部快振荡势随 y 缓慢变化时，用作用量 $J=\oint p_z\,dz$ 近似守恒。按此未除 $2\pi$ 的定义，$\partial J/\partial E_z=T_z$。固定 J 得 $\partial E_z/\partial y=-(\partial J/\partial y)/T_z$。慢运动受这个有效能量的梯度影响，不能直接把某一点的电势当作漂移赝势。

## 从理想到数值

[drift.py](../drift.py) 的理想关系取轴向、慢向动能每单位电荷量 $E_z,E_y$，漂移长度 $L$、快向等效长度 $W$、形状因子 $\kappa$。

$$
K=\frac{\kappa L}{W}\sqrt{\frac{E_z}{E_y}},\qquad \theta=\arctan\sqrt{E_y/E_z}.
$$

固定形状可反求 $E_y=E_z(\kappa L/(WK))^2$ 作为初值。`stripe_drift` 使用条带作用量和随位置改变的局部快周期。对转向点 $y_t$ 用 $y=y_t-(y_t-y_0)u^2$ 消除端点奇异。若中途剩余慢能量非正，先检查是否存在更早的折返。

`solve_slow_energy` 处理已给的连续支路和变号区间。把转折极值显式放入节点，避免漏掉相切根。`selection_required` 表示多个候选，要按几何和角度接受域选择。已知离开物理支路时用 `OutsideBranch`。失效节点和残差未达标的区间由 `rejected` 保留范围及原因。其他区间仍有根时报告 `partial`，不能认定唯一解。未知错误直接上报。加密积分与能量网格，比较完整三维轨迹的实际半周期计数。尖锐边缘、快速漂移和强耦合下需重新检验绝热假设。

[旧仓作用量、镜倾斜与漂移推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/adiabatic_drift_and_original_ion_foil.md)
