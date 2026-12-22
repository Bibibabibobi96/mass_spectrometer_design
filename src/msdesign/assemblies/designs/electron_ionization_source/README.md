# EI 装配与下游接受

[装配入口](design.py)用电离室局部系。供电子的实际 Mount 可为空、一个子装配或多根独立发射器，分别启用实际源。给定独立电子不创建虚拟硬件。上游已供应时不再重复释放。跨级供电统一参考，电极、通道和共用电源分别核对。给定额定电压不能替代电离点的真实相对能量。

```python
from msdesign.assemblies.designs.wehnelt_gun.design import example_gun
from msdesign.assemblies.designs.electron_ionization_source.design import electron_ionization_source, upstream_gun
from msdesign.components.ionization_cell import CrossedCell
from msdesign.components.collector.collector import PlanarCollector
from msdesign.geometry.solids import Cylinder

gun = example_gun().assembly()
cell = CrossedCell(.003, .006, .0005, .001)
supply = upstream_gun(gun, gun.frame("optics", "anode_exit"), cell, gap_m=.002)
plate = PlanarCollector(Cylinder(.002, .0005), grounded=False)
device = electron_ionization_source(cell, supplies=(supply,), collector=plate, collector_gap_m=.001)
geometry = device.layout("source", planes=True)
```

用完整实例路径取位姿及接线。给定气体只覆盖实际规定空间。场、电压、外加磁场和实际出生共用实验时钟，联合求解不在阳极或离子出口重启。公共阳极工况移除枪内阳极，用杯口对准电离室真实入口板，两侧共用该板，不按同电压合并。独立两板明确间距和孔径。

[产额](../../models/ion_extraction.py) 按一次单电离产生一对产物的假设，逐母核独立计数、容量、物种和继承权重。由实际有向引出和后级接受提供两级完整成员集合，观测不全不得传空集冒充零。每个离子的出生点、原电子行和两级选择可直接联查。有效电离区域由最终选择与原始权重共同确定，气体范围不等于有效区域。按原电子分组统计误差。用于联合试验的电子状态要保留发射器实例与该组实际出生的对应。相对权重只支持相对量。

物理输入见[实际分项和稀有事件](../../../physics/collisions/theory.md#电离数据与首反应)。
