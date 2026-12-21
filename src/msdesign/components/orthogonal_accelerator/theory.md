# 从出生位置到一阶时间焦点

## 分段求解

对长度 $d_i$、左右电势 $V_i,V_{i+1}$ 的区间，轴向加速度 $a_i=q(V_i-V_{i+1})/(md_i)$。粒子从区间内部出发时，场强仍按完整间距，实际位移用到下一个边界的有符号距离 $\Delta z$。由 $\Delta z=v_i t+a_i t^2/2$ 得 $v_f^2=v_i^2+2a_i\Delta z$。选当前运动分支最早的正根，正向单调段可用 $t=2\Delta z/(v_i+v_f)$ 避免相消。漂移段用 $\Delta z/v_i$。遇到转向、脉冲切换或静止分界时先重判运动分支。

## 无场焦距

以出口为原点、外向为正。取同次正穿的轴向速度 $v_e>0$，令 $b=1/v_e$，则无场漂移的到达时间为 $T=t_e+Db$。先选共同触发或各自出生计时。改变出生时刻时，两种时间的导数不同。静电增能按 $q(V_\mathrm{start}-V_\mathrm{exit})$ 计算，轴向场下还需加初始轴向动能才得到出口轴向动能，总动能另含横向贡献。

局部一阶焦距对指定扰动 $u$ 为 $D_1=-t'_e/b'$。若 $b'=0$ 而 $t'_e\ne0$ 则无有限解，两者均为零则该条件不定距。负值表示把出口速度向上游作无场外推，不能据此指定实际穿面、负的机械长度或场内焦点。场内聚焦须用到该面的真实运动另求。

对出生位置 $z$ 的最小二乘斜率置零，得到当前代码所用的等样本权重解

$$
D=-\frac{\operatorname{cov}(z,t_\mathrm{exit})}{\operatorname{cov}(z,1/v_\mathrm{exit})}.
$$

保持成员、权重与时基不变，若要使到达时间方差最小，无约束解是 $D_\mathrm{rms}=-\operatorname{cov}_w(t_e,b)/\operatorname{var}_w(b)$。两种统计距离与局部焦距通常不同。分母为零时无唯一统计解，接近零时先估计扰动敏感性。实际可用漂移还受场区、孔径和观测范围限制。

同一实验时钟下固定出生时刻，在同一有向面、同次穿面附近线性化到达时刻。δT ≈ b_z δz + b_v δv_z，位移用 m，速度用 m/s，时间用 s。若 δv_z = κ δz，则一阶聚焦要求 b_z + κ b_v = 0。仅扫位置只能测 b_z。只比较共同 ID，同时保留原母群及丢失 ID。跨脉冲边沿或穿面分支切换时不外推导数。相邻同场段可合并计算运动，保留实际电极和观测面。等势区保留漂移长度和时间。

若实际束流还有速度残差 $\epsilon$，一阶时间偏差还含 $b_v\epsilon$。消除相关斜率不能同时消除随机速度展宽。[Wiley 与 McLaren 的空间聚焦](https://masspec.scripps.edu/learn/ms/pdf/1955_WileyWC.pdf)及[相空间推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/orthogonal_accelerator/docs/theory/affine_phase_space_time_focus.md#L175)给出背景。
