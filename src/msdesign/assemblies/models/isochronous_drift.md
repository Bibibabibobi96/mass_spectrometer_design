# 由漂移周期选择注入条件

取[双镜的 A、B、e 和速度系数](mirror_period.md)。单个快周期内截面只缓慢变化，远离临界穿透、共振和强横向耦合时，可以把 $J=\oint p_z\,dz$ 当作绝热不变量。参考零势必须在各 y 截面之间统一。若每个截面都把中面势归零，必须把中面势随 y 的变化加回轴向**总能量**。在共同能量坐标中

$$
0=dA=B\,de+A_y\,dy,\qquad
F_y=-|q|\,de/dy=|q| A_y/B .
$$

慢向有效力来自整个快周期。局部绝热成立还需要核对相邻同相截面作用量变化，并与实际三维转向和相位对照。检查交叉场、条带端部、有限孔径、镜口和近分离轨道。仅把积分做得更精细，无法验证绝热假设。

## 固定作用量的返回解

[fixed_action_return](isochronous_drift.py) 接收每个截面给出的 `section(e, y) → (A, B)`，以及入口 $y_0,e_0$、指定首个慢转向 $y_t$ 和同一可达支路的能量区间。先算 $A_*=A(e_0,y_0)$，再逐截面解 $A(e(y),y)=A_*$。在连续物理支路内 $B>0$，所以给定 y 至多有一个根。由总能量守恒，入口慢能量为 $e(y_t)-e_0$，沿途剩余慢能量 $w(y)=e(y_t)-e(y)$。静态原路返回的时间和快周期数为

$$
t_r=\frac{2}{v_*}\int\frac{|dy|}{\sqrt{w(y)}},\qquad
K=\int\frac{|dy|}{B(e(y),y)\sqrt{w(y)}} .
$$

以上积分范围均为入口到首个慢转向。只有 B 不变时才有 $K=t_r/T_0$。`reduced_return_m_v` 为 $t_r v_*/2$，`sections` 依行进方向给出能量、周期及作用量闭合残差，包含端点。给定 $A=e/(1+y)$ 的归一化参考题，取 $e_0=1,y_0=0,y_t=1$，得 $w=1-y$，两项约化积分分别是 2 和 $10/3$。

用 $y=y_t-(y_t-y_0)u^2$ 消掉简单转向的平方根奇异。固定末端能量检查两档单边作用量差，不能辨明线性回升就拒绝返回。二次切触时返回时间发散。已知中间瓶颈或极值须传 `check_y_m`，任一处先耗尽慢能量就不能到达指定终点。离散检查无法证明两个节点之间没有窄势垒。比较不同求积阶数时还要留意末端两能量接近造成的有效数字损失。

## 快速估算与反求

[isochronous_drift.py](isochronous_drift.py) 的理想关系取轴向、慢向动能每单位电荷量 $E_z,E_y$，漂移长度 $L$、快向等效长度 $W$、形状因子 $\kappa$。

$$
K=\frac{\kappa L}{W}\sqrt{\frac{E_z}{E_y}},\qquad \theta=\arctan\sqrt{E_y/E_z}.
$$

固定形状可反求 $E_y=E_z(\kappa L/(WK))^2$ 作为初值。`stripe_drift` 接收 `widths_m(y)` 返回的单程总宽序列及同序势垒。倾斜时另传 `shortening_m(y)`，正值表示零势段缩短。`select_stripe_drift` 的共同幅度反求只适用于平行镜。局部快周期和比较假设见[两种结构推导](stripe_comparison.md)。

固定其他量时 $\partial K/\partial E_y=-K/(2E_y)$。形状或工作点随能量改变时不得套用。`stripe_drift` 以裸镜 $B_0$ 线性化能量变化，取 $w(y)\simeq[\Delta A(e_0,y)-\Delta A(e_0,y_t)]/B_0$，相位积分仍用 $B_0+\Delta B(e_0,y)$。`select_stripe_drift` 在这一近似内反求偏压，固定作用量方案须用自身的 K 重新求根。

固定 $W,L,\kappa,E_z$ 为正时，$K$ 关于 $E_y$ 严格递减，`ideal_slow_energy_v` 直接给出唯一正解。形状或周期随工作点变化时，`solve_slow_energy` 检查节点零值和变号区间。须把已知极值列为节点，否则可能漏掉相切根。能量容差控制定位，周期比残差另验，不把接近零的同号端点直接认作根。

`branch_directions` 按相邻节点指定专业上已证明连续且严格递增（1）、递减（−1）或未知（0），缺省全未知。禁止凭端点大小或扫描趋势宣称单调。只有覆盖整个指定范围时才给 `unique` 或 `no_root`。未证明的单候选为 `candidate`，未检出为 `not_found`。多个候选为 `selection_required`，按明确的几何、角度或工作点条件选取。`ratio_residuals` 与候选一一对应，`unresolved_v` 保留可能还有其他解的区间。

已知离开物理支路时用 `OutsideBranch`。`rejected` 保留无效位置或求根失败区间与原因。有排除或失败且仍有候选时报 `partial`，没有候选时区分 `unresolved` 和 `numerical_failure`。未知错误直接上报。`select_stripe_drift` 通过 `search` 返回上述依据，`candidates` 保留各组条带电压和运动量。加密积分与能量网格，比较完整三维轨迹的实际半周期计数。尖锐边缘、快速漂移和强耦合下需重新检验绝热假设。

[旧仓作用量、镜倾斜与漂移推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/adiabatic_drift_and_original_ion_foil.md)
