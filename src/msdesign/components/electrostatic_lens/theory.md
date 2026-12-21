# 轴对称静电光学

## 由壁面到场

半径 $a$ 的无限管内为无源真空。对轴向作傅里叶分解，由拉普拉斯方程得到径向正则解 $I_0(kr)/I_0(ka)$。将壁上第 $j$ 个阶跃 $\Delta V_j$ 分解成正弦积分，内部电势为

$$
\Phi(r,z) = \frac{V_L+V_R}{2}+
\sum_j \frac{\Delta V_j}{\pi}\int_0^\infty
\frac{\sin(k(z-z_j))}{k}\frac{I_0(kr)}{I_0(ka)}\,dk .
$$

轴向和径向分别对正弦与 $I_0$ 微分，再取负号。采用 $ka$ 无量纲积分及指数缩放。大轴向跨度或靠近壁面时需复核求积，未收敛直接报告。真实间隙、邻近部件和有限端部需要另求场。参考 [Bertram](https://doi.org/10.1109/JRPROC.1940.225886) 与 [双管透镜场和轨迹独立数值研究](https://nvlpubs.nist.gov/nistpubs/jres/76A/jresv76An1p27_A1b.pdf)。

## 由场到一阶运动

静态轴对称真空，非相对论且无其他作用。由拉普拉斯方程逐次匹配幂次得 $\Phi=\Phi_0-r^2\Phi_0''/4+r^4\Phi_0^{(4)}/64+\cdots$。令 $K=K_{\rm in}+q(\Phi_{\rm in}-\Phi_0)$，则 $K'=qE_z$。将 $m\ddot x=q x\Phi_0''/2$ 按正向 z 换元，代入 $m\dot z^2=2K$ 与 $m\ddot z=K'$，得

$$
x''+\frac{K'}{2K}x'+\frac{K''}{4K}x=0,\quad
u=(K/K_{\rm in})^{1/4}x,\qquad
u''+\frac3{16}(K'/K)^2u=0.
$$

小孔跨越极薄场变区，假定位置和能量近似不变，积分原方程得薄透镜强度 $q(E_{\rm after}-E_{\rm before})/(4K)$。理想薄孔和已解析端场二选一，不重复施力。真实孔内需核对离轴场与截断。

计算使用后式（Picht 方程）。有轴场时电势和负轴场构造分段三次 Hermite 插值，只有势时采用三次样条。检查所有端点和内极值的 $K>0$。在每个结点结束积分步，入口出口均按 $u'=(K/K_{\rm in})^{1/4}(x'+xK'/4K)$ 转换。由原方程 Wronskian 得行列式 $\sqrt{K_{\rm in}/K_{\rm out}}$。端面仍有场时，矩阵仍可用，不能把后续有场区当成漂移。分开改变轴向采样、原场离散和积分精度。参考 [Hinterberger](https://cds.cern.ch/record/1005034/files/p27.pdf)、[Kalvas](https://arxiv.org/pdf/1401.3951#page=5)、[CPO](https://electronoptics.com/application-help/lens-properties-2d.html) 和 [SIMION](https://simion.com/info/paraxial_approximation.html)。

## 失效与独立对照

叠加 $b(x^2-y^2)$ 不改变轴上电势和轴场，却使两方向的聚焦相反。输入轴线本身无法证明对称、静态或无空间电荷。偏心装配、RF 与邻近非对称电极先核实际场。反射、损失、绕行、换分支或样本缺测不能继续使用同一局部关系。不给固定孔径比例作通用近轴保证。

独立对照用 $\Phi=a(z^2-r^2/2)$。当 $qa>0$ 时轴向为频率 $\omega=\sqrt{2qa/m}$ 的简谐运动，横向为增长率 $\omega/\sqrt2$ 的双曲运动。由时域解直接求同面位置和斜率，不依赖近轴积分。另用匀加速、孔两侧场差、浸没透镜及等势退化检查符号。三电极理想算例同时保留先加速和先减速分支，物理可用性需核实真实结构。
