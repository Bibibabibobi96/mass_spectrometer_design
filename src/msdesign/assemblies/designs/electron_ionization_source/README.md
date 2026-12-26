# EI 装配与下游接受

[装配入口](design.py)用电离室局部系。供电子的实际 Mount 可为空、一个子装配或多根独立发射器，分别启用实际源。给定独立电子不创建虚拟硬件。上游已供应时不再重复释放。跨级供电统一参考，电极、通道和共用电源分别核对。给定额定电压不能替代电离点的真实相对能量。

```python
from msdesign.assemblies.designs.wehnelt_gun.design import example_gun
from msdesign.assemblies.designs.electron_ionization_source.design import electron_ionization_source, upstream_gun
from msdesign.components.ionization_cell import CrossedCell
from msdesign.components.collector.collector import PlanarCollector
from msdesign.geometry.solids import Cylinder

gun = example_gun().design.assembly
cell = CrossedCell.square(.003, .006, .0005, .001)
supply = upstream_gun(gun, gun.frame("optics", "anode_exit"), cell, gap_m=.002)
plate = PlanarCollector(Cylinder(.002, .0005), grounded=False)
device = electron_ionization_source(cell, supplies=(supply,), collector=plate, collector_gap_m=.001)
geometry = device.layout("source", planes=True)
```

用完整实例路径取位姿及接线。给定气体只覆盖实际规定空间。场、电压、外加磁场和实际出生共用实验时钟，联合求解不在阳极或离子出口重启。公共阳极工况移除枪内阳极，用杯口对准电离室真实入口板，两侧共用该板，不按同电压合并。独立两板明确间距和孔径。

[产额](../../models/ion_extraction.py) 按一次单电离产生一对产物的假设，逐母核独立计数、容量、物种和继承权重。`extracted` 必须是观测窗内从引出极外端面向外穿过有效孔径的完整离子键集合，重复穿越只计一次。只观察引出时省略 `accepted`，以 `contributions(stage="extracted")` 查原电子。未观测的后级返回 `None`，请求该级贡献时报错。只有实际观察了下游且确无符合条件的离子，才传空集合。每个离子的出生点、原电子行和两级选择可直接联查。有效电离区域由最终选择与原始权重共同确定，气体范围不等于有效区域。按原电子分组统计误差。用于联合试验的电子状态要保留发射器实例与该组实际出生的对应。相对权重只支持相对量。

**从图上追溯。** 用[事件行](../../../visualization/selection.py)传试次、原母群、事件作用域、原 ID、事件序号、发生时刻和位置。一个原电子多次作用时，显示相同母 ID 的不同事件，点选后以原事件键查产物。次级粒子的轨迹另用自己的实际母群和试次，经直接来源回查。条件估计单独成层，保留每份样本到原粒子的对应。重排、抽稀和换帧后沿用原键，禁止按画面点序配对或把未知画成零贡献。

物理输入见[实际分项和稀有事件](../../../physics/collisions/theory.md#电离数据与首反应)。

## 联合求解的判据

五匝枪、独立阳极与交叉电离室相隔 1 mm，灯丝、杯极、阳极、排斥板、引出极与电子收集板依次为 −70、−70.5、0、2、−5、3 V。在相同 48 个电子、5 µm 启动偏移、20 ps 最大粒子步下，COMSOL 80487 单元时有 4 个电子求交失败。132315 单元时这四个分别有杯极、收集板和两次灯丝接触。全批 9 个电子在气体区域有运动样本，动能 67.36 至 72.30 eV。必须按轨迹相对气体的速度计算截面。消失解除不代表收集比例已网格收敛。

继续加密至 351147 单元时，34 号从进入气体变为回撞灯丝。与 SIMION 的 75 µm 场格及 5 µm 局部碰撞格相比，进入气体的 8 个原电子与收集的 7 个原电子逐一相同，但截至 16 ns，16、24、30 号在接触、离域或仍飞的判断上仍有差异。25 个同位置探针的电势差均小于 9 mV，最大场矢量差仍有 44.53 V/m。须分别核对局部场、接触、参与反应的原电子和后级接受。网格改变了参与反应的电子时，须在新场上重新计算，不能手工删除原事件后沿用其余结果。

**实际引出。** 在同一时钟上先核对产物出生，再用 `sampled_crossings` 核对外端面、正向速度和有效孔径。用 `clearance_m` 回查孔道及上游路径，必要时以 `first_chord_entry` 和更密的轨迹排查两帧间穿入。落在实体边缘或误差足以改变归类时保留未决。撞壁、从板外绕过、仍飞和下游接受分列。窗口截止后不能外推。

在上述五匝联合结构中，气体为 6×10²¹ m⁻³ 冷氮气，完整路径均从 48 个原电子开始。COMSOL 到 3 µs，6 枚正离子中 1 枚穿孔、5 枚撞极。SIMION 采用灯丝局部场和灯丝、杯口、孔口、收集板四处局部判碰，到 5 µs，8 枚中 2 枚穿孔、5 枚撞极、1 枚从外缘绕过。后者过外端面时半径约 3.434 mm，超过极板半径 3 mm。两套模型未设正离子后级。随机反应、步长和新产物初速不同，仅验证各自事件到终态的追溯，不能当作效率基准。

检查步长时固定各电子逐事件的反应阈值，按气区内路径累计光学深度。另一次 SIMION 对照仅将气区电子步长上限从 5 减至 2.5 ps，六次电离的直接母电子与唯一穿孔离子相同，反应位置仍相差最多 16.4 µm。改变抽数顺序后不能按序号配对或把事件数之差归因于步长。

独立电子对照中，12 个 70 eV 电子穿过氮气区域，给定 10¹⁹ m⁻³ 冷靶，仅计首次母离子通道。每个电子按首次电离条件抽 3 个样本。加入下游板后的共同场中，SIMION 与 COMSOL 同样有 12 个样本通过引出孔并命中下游板，按原电子归一的贡献分别为 0.000356831 和 0.000356834。此值限于给定产物分配与选区。比较不同后级结构要连同上游场重新计算，禁止把换板前的源直接拼到换板后的轨迹。
