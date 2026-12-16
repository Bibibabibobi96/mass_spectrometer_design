# 设计关系与边界

## 正交加速

同一实验时钟下固定出生时刻，在同一有向面、同次穿面附近线性化到达时刻。δT ≈ b_z δz + b_v δv_z，位移用 m，速度用 m/s，时间用 s。若 δv_z = κ δz，则一阶聚焦要求 b_z + κ b_v = 0。仅扫位置只能测 b_z。只比较共同 ID，同时保留原母群及丢失 ID。跨脉冲边沿或穿面分支切换时不外推导数。理想相邻区 E₂ = E₃ 时可合成一区。

[相空间推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/orthogonal_accelerator/docs/theory/affine_phase_space_time_focus.md#L175) · [斜率与样本](validation.md#单反射与几何)

## 单反射飞行

到达时刻减各自出生时刻得到年龄，减同一脉冲起点得到共同触发延迟。两种极差不可互换。按指定上游焦面到镜入口、再从入口到检测面的等效漂移长度之和定义 L。名义两级模型中第一级长度 d₁ 满足 0 < d₁ < L/4，长度均用 m。还要逐能量核查是否穿过第一级且在背板前转向。匀强段以 v_z² + 2a_z Δz 判断能否到达边界，零速切触不算有向穿越。

[时基与焦面](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/single_reflection_oa_tof/docs/theory/source_to_detector_phase_space_framework.md#L50) · [两级推导](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/single_reflection_oa_tof/docs/theory/dual_stage_reflectron.md#L266) · [转向验证](validation.md#单反射与几何)

## 射频驱动

两相交流电压为 ±A sin(2πf(t−t₀)+φ)。对称反相时 A = 单极峰峰值 / 2 = 差分峰峰值 / 4。A = 70 V、f = 1.1 MHz、φ = 0 rad 时，两相在 t₀ = 0.07 µs 同时过零，四分之一周期后分别为 +70 和 −70 V。慢变赝势不能给出瞬时相位，也不能代替气体碰撞模型。

[四极杆约定](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/rf_multipole/docs/theory/quadrupole.md#L13) · [波形与步长](validation.md#留存原生结果的复核范围)

## 多反射飞行

同相返回的全周期为 T₀（s），半周期为 T₀/2，按参考速度 v（m/s）计的等效长度 W = vT₀/2（m）。三个能量点等时不足以判断横向稳定。理想静电几何所有长度乘 s，电势与初速不变，场强乘 1/s，对应速度不变，飞行时间乘 s。局部未缩尺、时变场和气体条件需要另验。

[周期约定](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/theory/index.md#L52) · [成对结果](validation.md#留存原生结果的复核范围)
