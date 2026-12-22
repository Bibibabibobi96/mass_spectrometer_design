# 热发射与平面二极管

[独立计算](emission.py) 中电流取大小。平衡速度分布穿过单位面积的粒子数多一个外法向速度因子。以 $s^2=k_BT/m$ 记单分量方差，外法向 $v_n>0$ 的通量概率密度为 $v_n\exp[-v_n^2/(2s^2)]/s^2$，两个切向仍为独立零均值高斯。法向能量呈均值 $k_BT$ 的指数分布，总动能均值 $2k_BT$，方向余弦分布密度 $2\cos\theta$。对真空功函数 W 和有效系数 A，供给电流密度 $J_s=AT^2\exp[-W/(k_BT)]$。材料名称不能单独确定 A 或 W。给定温度、外加场、表面功函数降低及自洽热平衡分开判断。

对间距 d、电压 V 的无限平板稳态无碰撞真空二极管，取 e 为正的元电荷。冷极限有 $v=\sqrt{2e\phi/m}$，$\phi''=J/(\epsilon_0 v)$。阴极零场时积分得 $\phi=V(x/d)^{4/3}$ 和 $J=4\epsilon_0\sqrt{2e/m}V^{3/2}/(9d^2)$。

有限温度令 $V_T=k_BT/e,\ b=-\phi_{\min}/V_T,\ u=\sqrt{(\phi-\phi_{\min})/V_T}$。法向能量足以越过最低点的比例为 $\exp(-b)$，$J=J_s\exp(-b)$。积分通量除以局部速度，最低点上游还要计返回流，得到

$$\phi''=C\exp(u^2)\operatorname{erfc}(\pm u),\qquad C=\frac{J}{\epsilon_0}\sqrt{\frac{\pi m}{2k_BT}}.$$

上游取负号，下游取正号。最低点处场为零，乘 $\phi'$ 积分后两段长度均为

$$\sqrt{\frac{V_T}{2C}}\int_0^{u_{\rm end}}
\frac{2u\,du}{\sqrt{\exp(u^2)\operatorname{erfc}(\pm u)-1\pm2u/\sqrt{\pi}}}.$$

端点分别取 $\sqrt b$ 和 $\sqrt{b+V/V_T}$。两段相加等于 d，求非负根。零势垒时计算长度已不小于 d 则为供给受限，最低点在阴极。该解不适用于有横向漏失、气体碰撞、时变注入或真实三维枪的绝对电流预测。

[COMSOL 热二极管示例](https://doc.comsol.com/6.4/doc/com.comsol.help.models.particle.planar_diode/planar_diode.html)使用 1 mm、100 V、2500 K、4.5 eV 及 1.1×10⁶ A/(m² K²)。独立积分给出 2673.42 A/m²、10.8363 µm、−167.966 mV。以这三项从最低点分别积分二阶方程可恢复 0、100 V。将模板参考三项代回同一方程，阳极约 96.31 V。该差异不能单独归因于有限元误差，比较时须分别列出参考解、实际工作条件、发射离散与反馈迭代结果。

实算须把发射能力和通过电流分开。上述热二极管的供给为 5830.05 A/m²。COMSOL 反馈 1 次尚无势垒，50 次为 2687.45 A/m²、12.782 µm、−178.31 mV。电流接近独立解不保证最低点的位置或深度也已收敛。冷极限另用 [Child 定律示例](https://doc.comsol.com/6.4/doc/com.comsol.help.models.particle.childs_law_benchmark/childs_law_benchmark.html) 比较，理论 14.7612 A，模拟电流大小 14.4413 A。SIMION 在 10 mm、1000 V 平板直接给定解析电荷的单元平均值，100 至 400 格的轴上最大电势误差从 0.735 降至 0.120 V。这仅检验 Poisson 求场，不能证明发射反馈。
