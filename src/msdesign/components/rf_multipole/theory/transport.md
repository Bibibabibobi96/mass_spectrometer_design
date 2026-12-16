# 传输与下游匹配

保留同一批出生粒子，先在出口有向面记录 $(x,y,v_x,v_y,v_z,t)$、权重与 RF 相位。将出口穿面统计和 OA 触发时刻的束团占据分开。前者是流量样本，后者会受停留时间影响。漂移距离 $D$ 在无场且 $v_z>0$ 时增加 $D/v_z$ 的延迟，速度展宽会转成相位和位置展宽。

比较不同孔径时保持出生和驱动可比，同时报告完整母群通过率、共同 ID 的变化和新增损失。窄孔可能只通过束心，较小的出口宽度未必改善整机产额。先核对杆内损失，再隔离出口边缘和接口间隙。

有气体时记录压强区、温度、截面来源、碰撞模型及随机序列。分别细化 RF 周期内的积分步和碰撞处理，检查相位采样与能量分布。仅有赝势的比较不能说明特定触发时刻的相位。[出口相空间研究](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/rf_multipole/docs/theory/exit_phase_space_control.md)
