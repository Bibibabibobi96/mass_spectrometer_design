# 由漂移周期选择注入条件

在局部快振荡势随 y 缓慢变化时，用作用量 $J=\oint p_z\,dz$ 近似守恒。按此未除 $2\pi$ 的定义，$\partial J/\partial E_z=T_z$。固定 J 得 $\partial E_z/\partial y=-(\partial J/\partial y)/T_z$。慢运动受这个有效能量的梯度影响，不能直接把某一点的电势当作漂移赝势。

## 从理想到数值

[isochronous_drift.py](isochronous_drift.py) 的理想关系取轴向、慢向动能每单位电荷量 $E_z,E_y$，漂移长度 $L$、快向等效长度 $W$、形状因子 $\kappa$。

$$
K=\frac{\kappa L}{W}\sqrt{\frac{E_z}{E_y}},\qquad \theta=\arctan\sqrt{E_y/E_z}.
$$

固定形状可反求 $E_y=E_z(\kappa L/(WK))^2$ 作为初值。`stripe_drift` 接收 `widths_m(y)` 返回的单程总宽序列及同序势垒。倾斜时另传 `shortening_m(y)`，正值表示零势段缩短。`select_stripe_drift` 的共同幅度反求只适用于平行镜。局部快周期和比较假设见[两种结构推导](stripe_comparison.md)。对转向点 $y_t$ 用 $y=y_t-(y_t-y_0)u^2$ 消除端点奇异。若中途剩余慢能量非正，先检查是否存在更早的折返。

固定 $W,L,\kappa,E_z$ 为正时，$K$ 关于 $E_y$ 严格递减，`ideal_slow_energy_v` 直接给出唯一正解。形状或周期随工作点变化时，`solve_slow_energy` 检查节点零值和变号区间。须把已知极值列为节点，否则可能漏掉相切根。能量容差控制定位，周期比残差另验，不把接近零的同号端点直接认作根。

`branch_directions` 按相邻节点指定专业上已证明连续且严格递增（1）、递减（−1）或未知（0），缺省全未知。禁止凭端点大小或扫描趋势宣称单调。只有覆盖整个指定范围时才给 `unique` 或 `no_root`。未证明的单候选为 `candidate`，未检出为 `not_found`。多个候选为 `selection_required`，按明确的几何、角度或工作点条件选取。`ratio_residuals` 与候选一一对应，`unresolved_v` 保留可能还有其他解的区间。

已知离开物理支路时用 `OutsideBranch`。`rejected` 保留无效位置或求根失败区间与原因。有排除或失败且仍有候选时报 `partial`，没有候选时区分 `unresolved` 和 `numerical_failure`。未知错误直接上报。`select_stripe_drift` 通过 `search` 返回上述依据，`candidates` 保留各组条带电压和运动量。加密积分与能量网格，比较完整三维轨迹的实际半周期计数。尖锐边缘、快速漂移和强耦合下需重新检验绝热假设。

[旧仓作用量、镜倾斜与漂移推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/adiabatic_drift_and_original_ion_foil.md)
