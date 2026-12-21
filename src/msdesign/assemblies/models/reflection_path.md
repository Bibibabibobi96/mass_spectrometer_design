# 任意次平面反射与到达时间

[reflection_path](reflection_path.py) 计算指定路径的局部响应。已知一束粒子在起始面的时刻、位置、速度，以及按实际顺序给出的零至多次访镜和最后的观测面。可重复访问同一安装实例，可有不平行的镜。V、W 等外形名称不决定访问顺序、次数或计时。每次访问指从入口正穿到同一入口负穿，同一面的两次访问不必有相同法向能量。

## 从一次漂移和一次返回推到全程

在同一实验系和时钟中以 $t,\mathbf x,\mathbf v$ 起算。下一平面上一点为 $\mathbf c$，指向所需穿越方向的单位法向为 $\mathbf n$。相邻入口间为等势、无力、直线运动，故

$$
h=\frac{(\mathbf c-\mathbf x)\cdot\mathbf n}{\mathbf v\cdot\mathbf n},\qquad
t_+=t+h,\quad \mathbf x_+=\mathbf x+h\mathbf v.
$$

要求分子、分母均正。访镜时入口法向指向镜内，令 $v_n=\mathbf v\cdot\mathbf n$，$\mathbf v_t=\mathbf v-v_n\mathbf n$。取该次入射的法向能量每绝对电荷 $W=mv_n^2/(2|q|)$，由独立的静态平面镜提供往返时间 $R(W)$。法向运动返回同一点，切向不受力。因此

$$
t_-=t_++R,\quad \mathbf x_-=\mathbf x_++R\mathbf v_t,\quad
\mathbf v_-=\mathbf v-2v_n\mathbf n.
$$

把这三项代回下一次漂移即可。若把反射简化成在入口瞬时折返，会同时遗漏镜内时间和横向位移。入射速度沿 z、入口法向为 $(1,0,1)/\sqrt2$ 时，100 V 轴向入射只给该镜 50 V 法向能量，返回沿 −x，镜内 z 位移为 $vR/2$。末面沿自身指定正向或反向计时，不再加返回项。

## 输入和判据

- 先声明扰动量 u、中心点、保持不变的条件和时基。传入时刻 `(n+1,)`、位置和速度 `(n+1, 3)`，第 k 行均为同一个 $\Delta u$ 的 k 次幂系数，含第零行。只需正算时 n 可为零。所有长度用 m，时间用 s。
- 每次给 `(entrance, energy_v, round_trip_s)`。入口为安装后的有向面，后两项来自同一物种该次的单镜解，时间展开变量固定为 $\Delta W$（V）。根据投影复核中心能量，要求响应阶数足够。装配关系不调用部件，不知道电极数或背板电压。
- 由速度系数相乘得到 $W(u)$，将 $W(u)-W_0$ 代入返回时间多项式。逐次保留至 n 阶，漂移分子也随位置变化。`crossings` 给出每次的面键和方向。输出按穿越、幂次、坐标排列，取 `time_s[-1]` 为最终到达。前 n 个非常数项同时消失才满足该变量的 n 阶联合聚焦。
- 若末面沿穿越法向平移 $\Delta D$ 且末段始终无场，到达时间增量为 $\Delta D/(\mathbf v\cdot\mathbf n)$。`focus_shift` 求使一阶项消失的有符号位移。零分母时区分无有限解和任意距离。结果不承诺安装空间或孔径，需重新放置后复算。
- 先给物理路径假设，再独立连续追踪。`directed_crossings` 只适用于从记录起点完整列出每次指定面同向穿越的路径。每个面键、方向分开编号。若从中间开始或早先已穿过探测面，按实际穿越序号显式选事件。用 `segment_times` 核对同一批 ID 的时间顺序，另对照转向、位置、速度及首撞。缺事件不以解析时间补齐。

## 多个安装尺寸一起反求

在固定轴向势、入射状态、平面法线、镜内延迟律和访问分支下，平移不改变每次的速度。固定出发状态，每次漂移对各平面位置都是仿射的。可从末面反推所有平移的时间响应，无需逐个尺寸重飞。

令末面法线为 $\mathbf n_d$，末速为 $\mathbf v_d$，初置 $\lambda=\mathbf n_d/(\mathbf n_d\cdot\mathbf v_d)$。末面平移的时间系数为 $\lambda$，上游起点平移的系数为 $-\lambda$。逆序经过镜面时，其入口的漂移变化为 $\delta h=\mathbf n\cdot(\delta\mathbf c-\delta\mathbf x)/(\mathbf v\cdot\mathbf n)$。入口移动同时使后续起点改变 $\delta\mathbf x+\mathbf v\delta h$。因为 $\lambda\cdot\mathbf v_-=1$，该镜的位移系数为

$$
\mathbf b=\frac{1-\lambda\cdot\mathbf v}{\mathbf v\cdot\mathbf n}\mathbf n
=-2(\lambda\cdot\mathbf n)\mathbf n,\qquad \lambda\gets\lambda+\mathbf b.
$$

同一面每次访问的系数累加。`path.translation_slopes(*motions)` 每项为一个尺寸对应的「安装面键 → 每米尺寸变化的三维位移」映射，得该粒子的到达响应行，单位 s/m。计算只用各自参考行，有限束团逐粒子求响应。例中右、左、右三次访镜，两镜和末面分别沿 +z 平移的系数为 $(4,-2,-1)/v$。倾斜镜不能按访问数套用。

单尺寸 $T_i(D)=A_i+B_i D$。固定成员对方差求导，得 $D_*=-\operatorname{Cov}(A,B)/\operatorname{Var}(B)$。`rms_distance` 取当前时间和每米响应，返回相对当前安装的位移。若所有粒子等斜率，任意位移都不影响标准差。硬区间内取最近可行点。多尺寸用[受约束展宽](../../analysis/theory.md#实际可调方向)。多模式共享机械尺寸要共享同一列，各模式的时间及响应先分别去中心，再按声明权重拼行给 `constrained_fit`，避免把模式间平均时间差当成峰宽。独立电压用各自列。改变镜内场长、转角、法向能量或跨越波形边沿时应重新求响应。

## 有效范围

这里只核对标称入口、返回和目标面的孔径。只在已证明访问顺序、参考面、孔径接收和各转向分支不变的邻域解释导数。不能从预设顺序推断哪个实体先被撞到。有限边缘场、内部遮挡、偏置漂移、随时间切换的反射势和气体作用都需按真实条件传播。解析组合不把上一段轨迹重生为下一段粒子。

[连续对照](../../../../tests/test_reflection_path.py)用一个场中的两个平行镜，粒子以非零横向速度依次访问右、左、右镜。第二次回到右镜时核对同一方向的第二次穿面。三个往返和最后的探测共七个事件，用独立的三维积分逐项比较。该范围与[多反射 TOF 综述](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/mas.21915)中的完整仪器光学、实际束流接受度分开。
