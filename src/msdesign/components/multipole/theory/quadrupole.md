# 四极杆的电压与稳定区

按相对杆同电势、相邻杆反相的约定，取 x 杆对地电势 $U+A\cos\Omega t$，y 杆取反，$r_0$ 为内切半径。轴旁理想势为 $\varphi=(U+A\cos\Omega t)(x^2-y^2)/r_0^2$。这里 $A$ 为单杆零到峰值。当前理想驱动对应无直流项，选择正弦时相应平移相位。

以 $\xi=\Omega t/2$ 代入 $m\ddot x=-Q\partial_x\varphi$，得到 $x''+(a_x-2q_x\cos2\xi)x=0$，其中

$$
a_x=\frac{8QU}{mr_0^2\Omega^2},\qquad q_x=-\frac{4QA}{mr_0^2\Omega^2},\qquad
(a_y,q_y)=(-a_x,-q_x).
$$

$Q$ 是粒子电荷；更换电势归一化或相位原点时参数可能差一倍或变号。两个方向都要稳定。保持尺寸和频率时按 $Q/m$ 扫描工作点。有限杆中还要比较入口相位、横向幅度和实际经历的周期数，不能从无限长稳定区直接读出透过率。

[旧仓电压约定](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/rf_multipole/docs/theory/quadrupole.md#L13) · [有限长度四极杆研究](https://www.liverpool.ac.uk/media/livacuk/massspectrometry/pdfs/Computer%2Csimulation%2Cof%2Cthe%2Cmass%2Cfilter%2Cfor%2Ca%2Cfinite%2Clength%2Cquadrupole.pdf)
