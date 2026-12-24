# 分开确认入射、撞击和聚焦

**有效面命中。** [Incidents](../../analysis/detection/incidents.py) 在完整双向观测中选择指定的负向返回序号，要求这是接触前该面最后一次穿越。给出 `target=(实例, 实体)`、撞击面深度 `offset_m`、深度公差 `depth_atol_m` 和接触时刻闭窗 `gate_s`。核对实际终止接触、面内孔径及深度。无法识别的接触或缺少终止位置时保留证据不足。到时仍有机会的粒子单列。该结果不含探测效率和电子学响应。

[return_beam](return_detection.py) 只接受来自正式母群、同时指定实体和返回序号的入射记录，不额外接收可替换的名单。按指定返回支路匹配通过者的 ID、权重、入口到时和撞击到时。两列共用 `origin_s` 给定的时钟原点，门窗仍使用实验时钟。`outcomes` 包含完整母群，`timing` 是命中子集的加权矩和协方差，没有正权重命中则为空。损失归因另读真实终态。响应效率、增益、展宽和电子学属于后续响应模型。

### 从真实束团到分辨率

- 中心参考用于工作点，扰动参考用于斜率。人工分布要说明抽样权重。真实入口束团只支持入口条件下的结论。整机从原始出生追踪，保留未达和仍在飞行者。电离后用 [product_totals](../../analysis/beam/population.py) 回连母群，产物数与有贡献的母粒子数分别报告，包括零贡献母粒子。不同后代不能当作独立重复。
- 对相同路径用 [segment_times](../../analysis/beam/passage.py) 拆分时间。总时间方差为各段协方差矩阵所有元素之和，不能把各段最小峰宽直接相加。按可控制的入口条件 $X$ 分组，$\mathrm{Var}(t)=\mathbb E[\mathrm{Var}(t|X)]+\mathrm{Var}(\mathbb E[t|X])$。只能依赖 X 逐粒子平移到时的理想补偿最多消掉后一项。分箱、选择性损失或更换路径都会改变估计，须同时列出命中率和共同成员。详见[条件相空间](../../analysis/theory.md#条件相空间与可补偿性)。
- 由分支内的 $\mu=m/|q|$ 标定 $t(\mu)$，窄峰 $R=\mu|dt/d\mu|/\Delta t$。仅对已验证的 $t=t_0+c\sqrt\mu$ 才化为 $(t-t_0)/(2\Delta t)$。`equivalent_resolution` 输入的是逆标定斜率 $d\mu/dt$。用实测峰形取相同定义的宽度。各质量与通过次数用不同窗口交给 [possible_origins](../../analysis/spectra/attribution.py)，窗口重叠保留全部候选，零候选保留未归属。

`detector_focus(arrivals, offset_m=撞击面深度, reference_ids=参考ID, birth_axis=出生轴)` 需要原母群中三个不同的参考粒子，每个都须有唯一选中的向内入射。直接核对这份观测中相应粒子的接触终态。最后状态须恰在已知停止时刻，且不早于入射。撞击点须在横向孔径内，沿负法向的深度与给定值相差不超过 10⁻⁸ m。不得另传命中名单。此处复核的是三粒子几何聚焦，不能凭几何相符确认具名实体或检测效率。

出生轴由装配将 OA 局部正 z 方向转入实际坐标系。[旧仓旋转反例](https://github.com/Bibibabibobi96/mass_spectrometry/commit/65648a75376b3fda2c85f13a693251f4fdcb9542)表明方向反转会让斜率反号。要求出生位置在该轴方向共线，横向残差不超过 10⁻¹⁵ m，沿轴投影排序后检查等间距。以各自出生为零点的飞行时间为 $T_i$，斜率为 $(T_+-T_-)/(z_+-z_-)$，单位 s/m。中心点还可用于检查二阶弯曲。未给容差时只报告测量值。

斜率过大时依次检查样本、返回分支、探测面位置和上游扰动。把失去的 ID 单列。三粒子的局部斜率即使通过，也不能推出全束 FWHM 或质量分辨率。[数值验证背景](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/implementation_and_validation.md)
