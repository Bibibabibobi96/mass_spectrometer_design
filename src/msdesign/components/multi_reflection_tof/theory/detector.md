# 分开确认入射、撞击和聚焦

[incident_crossing](../detector.py) 从采样轨迹中找指定时刻以后有限孔径内首次向内穿越，返回当时的 `State`。检查面朝向、目标返回周期和采样覆盖。原生终止另给实际撞击证据。只有估计到达时间、缺少同一粒子的终止接触依据时，不能构造合格三粒子组。

**实际检测。** [detector_outcomes](../detector.py) 在完整双向观测中选择指定的负向返回序号，要求这是接触前该面最后一次穿越。给出 `target=(实例, 实体)`、撞击面深度 `offset_m`、深度公差 `depth_atol_m` 和接触时刻闭窗 `gate_s`。核对实际终止接触、面内孔径及深度。无法识别的接触或缺少终止位置时保留证据不足。到时仍有机会的粒子单列。该结果不含探测效率和电子学响应。

`detector_focus(arrivals, offset_m=撞击面深度, reference_ids=参考ID, birth_axis=出生轴)` 需要原母群中三个不同的参考粒子，每个都须有唯一选中的向内入射。直接核对这份观测中相应粒子的接触终态。最后状态须恰在已知停止时刻，且不早于入射。撞击点须在横向孔径内，沿负法向的深度与给定值相差不超过 10⁻⁸ m。不得另传命中名单。此处复核的是三粒子几何聚焦，不能凭几何相符确认具名实体或检测效率。

出生轴由装配将 OA 局部正 z 方向转入实际坐标系。[旧仓旋转反例](https://github.com/Bibibabibobi96/mass_spectrometry/commit/65648a75376b3fda2c85f13a693251f4fdcb9542)表明方向反转会让斜率反号。要求出生位置在该轴方向共线，横向残差不超过 10⁻¹⁵ m，沿轴投影排序后检查等间距。以各自出生为零点的飞行时间为 $T_i$，斜率为 $(T_+-T_-)/(z_+-z_-)$，单位 s/m。中心点还可用于检查二阶弯曲。未给容差时只报告测量值。

斜率过大时依次检查样本、返回分支、探测面位置和上游扰动。把失去的 ID 单列。三粒子的局部斜率即使通过，也不能推出全束 FWHM 或质量分辨率。[数值验证背景](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/implementation_and_validation.md)
