# 基础磁偏转

[MagneticSector](sector.py) 接收有限扇区 [SectorWindow](../../geometry/sector.py)。内外半径、全高与有符号扇角限定作用区。入口在 +x，正角沿 +y 入射。frames、planes 可用于安装与观测。此理想模型明确无电极和电势接线，不表示真实线圈、电源或磁极。与静电部件一起安装时仍须单独给出实际磁场。

由平面参考动能和半径用 magnetic_t 求有符号局部 Bz，反向用 radius_m。ideal_field 给定实际 Bz、安装位姿和实例，通过 trace_field 的 magnetic_field 接入。场外无数据，边界不代表磁极。optics 只适用于[径向端面的一阶作用](theory.md)。外部三维磁场图使用已有 GridDomain 和连续追踪，先核实方向、单位、位置、有效域与插值收敛，不把实测图套用常磁场端面公式。
