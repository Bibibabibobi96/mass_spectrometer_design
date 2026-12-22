# 热气体与弹性碰撞的独立参考

## 从自由程到真实靶速度

均匀静止冷靶，截面 $\sigma$ 不变，长度 $dx$ 上的条件事件概率为 $n\sigma dx$。无碰撞概率满足 $dP_0=-P_0 n\sigma dx$，故 $P_0=\exp(-n\sigma L)$，平均自由程为 $1/(n\sigma)$。真空和零截面没有有限自由程。[冷靶参考](../gas.py)不能用离子速度为零来判断热气体的碰撞率。

令 $\mathbf v$ 是离子速度，$\mathbf u$ 是中性粒子的瞬时速度，$f$ 是含体流的归一化气体速度分布，$g=|\mathbf v-\mathbf u|$。同一支分项作用的速率和实际受撞靶分布为

$$
\nu=n\int f(\mathbf u)\sigma(g)g\,d^3u,\qquad
f_{\rm hit}(\mathbf u)=\frac{f(\mathbf u)\sigma(g)g}{\langle \sigma g\rangle}.
$$

分母为零时无事件。随轨迹累计所有组分和分项的 $\int\sum\nu\,dt$，负指数为此前无碰撞概率。热速度单分量标准差 $s=\sqrt{k_BT/M}$，离子与体流同速、定截面时，速率为 $n\sigma s\sqrt{8/\pi}$，受撞靶相对体流的均方速率为 $4s^2$，普通气体则为 $3s^2$。[有限温度下的条件抽样](https://arxiv.org/abs/0806.0401)

## 一次反冲和连续热化

质量 $m,M$ 对应离子和中性靶。质心速度 $\mathbf c=(m\mathbf v+M\mathbf u)/(m+M)$，弹性散射后的离子速度为 $\mathbf c+M\mathbf g'/(m+M)$，相对速度只变方向。静止靶展开平方后，平均损失比例为

$$
\eta=\frac{2mM}{(m+M)^2}(1-\langle\cos\chi\rangle).
$$

$\chi$ 为质心系散射角。各向同性取余弦均值零，等质量正碰交换速度，前向散射无损失。对 28 u 冷靶，100 和 524 u 的各向同性单次均值分别为 34.18% 和 9.63%。这两个数不含碰撞频率。

[解析热化](transport.py)另取 $\sigma(g)g$ 为常数，均匀无场、热靶独立、质心系各向同性。此时受撞靶服从原气体分布。在体流系中对上式平方平均，交叉项消失，利用 $\langle u^2\rangle=3k_BT/M$ 得

$$
\langle K_{j+1}\rangle-K_*=(1-\eta)(\langle K_j\rangle-K_*),\quad
K_*=\tfrac32 k_BT.
$$

对均值 $\nu t$ 的泊松事件数求和，得到 $\langle K(t)\rangle=K_*+(K_0-K_*)\exp(-\eta\nu t)$。冷靶极限为零平衡能，零时间返回初值。这个指数律不适用于定截面 HS1。RF 下还须检验相位、碰撞和电场能量交换，稳态可能非热平衡。[多极阱缓冲气体研究](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.116.233003)

## 均匀输运

在固定体流 $\mathbf U$、加速度 $\mathbf a$ 和阻尼率 $\gamma>0$ 下，平均速度趋于 $\mathbf v_\infty=\mathbf U+\mathbf a/\gamma$。从确定初值出发，平均位移为 $\mathbf v_\infty t+(\mathbf v_0-\mathbf v_\infty)(1-e^{-\gamma t})/\gamma$。各轴独立白噪声强度取 $2D\gamma^2$，积分指数响应得单轴位移方差 $2D[t-(2b-b^2/2)/\gamma]$，$b=1-e^{-\gamma t}$。同一噪声影响末速度和位移，协方差为 $Db^2$。[联合增量](transport.py)保留此相关。只有低场热平衡才取 $D=k_BT/(m\gamma)$。

使用碰撞时刻、散射尾部、RF 相位或反应时应逐次追踪。连续模型只回答其系数适用范围内的输运问题。连续和离散模型的交叉检查需指定独立依据，不能用拟合过的同一数据再证明模型准确。

## 电离数据与首反应

[代表性通道](ionization.py) 中 N₂ 采用[2023 推荐表 10](https://doi.org/10.1063/5.0150618)的母离子 N₂⁺ 分项，16–200 eV，单位 10⁻²⁰ m²，首点以下明确用 [NIST 电离能](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7727379&Mask=20) 至 16 eV 的线性起始近似。70 eV 为 1.78，不能换用总栏 2.30。未分辨母离子内部态。Ar 使用 [eduPIC](https://doi.org/10.1088/1361-6595/ac0b55) 的[有效电离拟合](https://github.com/donkozoltan/eduPIC/blob/master/Cpp/eduPIC.cpp)，15.8–200 eV 以 0.1 eV 取点。它是一个有效模型，不代表实验分辨的 Ar⁺ 或多电荷分项。表均按靶静止系入射能量查询，不能外推。反应可用能按质心系扣阈值。指定一次单电离及主电子分配比例是额外模型假设，截面本身不能证明产物能谱或方向。

[Exposure](../../analysis/first_event.py) 接收原轨迹的实际时间区间及各段代表反应率，分段常数近似须在气体边界、速度急变和阈值处分段并细化。到本段前的生存率乘本段发生概率，再按各反应率占比拆分。条件时刻通过累计概率选段和段内截断指数反演。每份样本权重为原权重乘该反应首先发生的总概率再除以样本数。不得重复乘一次概率，或把条件样本计入实际级联。未改变原运动时只估计首事件，涉及能量变化和后代时用逐次追踪。
