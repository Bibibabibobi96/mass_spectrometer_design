# 装配

混合装配中，明确没有电极和电势输入的部件，其 electrodes 与 wiring(instance) 均为空元组。全装配均无电势输入时 wiring() 同样返回空元组。缺失接口或有电极却返回空接线仍报错。外加磁场独立指定，不能从电势组推断。

## 设计规则

只组合两件时直接给安装项。每个 Mount 由局部稳定标识、具体不可变部件设计或子装配、局部到父级的刚体位姿组成。Assembly 只要求安装项，按需加跨实例固定接线和同步。从明确标识生成完整身份。展示顺序、软件编号和粒子路线都不参与。重复安装同时定位电极、通道、观测、控制及局部区域。共用一个真实探测器就只安装一次。内部固定关系保留，外层只绑定公开输入。不同位置共享不可变设计，默认独立控制。

固定坐标直接给位姿。固定间距用两个具方向的参考系和偏移重建，重复设计用具名函数。各级位姿只施加一次。无端口、往返和分叉均可，安装层次不规定路线和终止。改变联动参数时重新调用对应构造函数，不同时维护间距和位置。移动装置不自动复用场。共同实体、边界及跨件加密由具体设计给出。稳定独立结构才建部件，不为每个虚拟截面建部件。

设计保留层次，使用时只提取所需事实。完整装配共同求场，从原始出生和统一时钟连续追踪。禁止子装配间重置、拼场或将预飞成员当成正式母群。电气对应见[电势与驱动](../fields/theory.md#谁给通道和电压)。

## 安装和取用

```python
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.multipole import RoundRodQuadrupole
from msdesign.geometry.placement import align
from msdesign.fields.drive import RFDrive, StaticDrive

q = RoundRodQuadrupole(.002, .001, 0., .01)
pose = align(q.frames["entrance"], q.frames["exit"], gap_m=.002)
pair = Assembly((Mount("first", q), Mount("second", q, pose)),
                shared=((("second", "rf"), ("first", "rf")),))
geometry = pair.layout("pair").electrode_geometry
table = pair.wiring().bind({("first", "rf"): RFDrive(100., 1e6),
                            ("first", "dc"): StaticDrive(5.),
                            ("second", "dc"): StaticDrive(-3.)})
```

[Mount 和 Assembly](assembly.py) 中省略位姿表示局部系和父系重合。局部名字不得含斜线。父级再次安装时按 `left/first` 等完整实例名使用 `instances`、`frame(instance, name)`、`refinements(instance, ...)`。对齐以目标参考系的横向偏移、轴向间隔和绕前向轴的转角确定。`layout(name, electrodes=False, planes=True)` 只取观测。`births(instance, local)` 仅将原始局部源转到实验系，粒子 ID、母群和时钟由实际出生给定。向整个装配取某项能力时每件都要有明确结果，已知没有相应实体可返回空元组。仅需个别实例时直接取其设计和位姿。固定连接用从输入、主输入的有序对，主输入在父级仍可见。独立相锁用 `locks`。重复使用时保留原约束，禁止父级穿过子装配改写内部连接。固定接线的作用范围与场解是否适用分别核对。

## 何处维护

- 具体结构、实际参照和专业角色由 designs 下的具名设计维护。参数变体和扫描点不建目录。稳定内部约束不能在重复安装时丢弃。
- 只有确实跨件的科学关系才进入 models。明确参与的物理量、假设、独立依据和失效范围，模型不依赖具体设计。先求参数再构造装配，或取实际安装事实再调用模型。
- 公式、设计、工况、场、实际运动、统计和最终结论分别判断复用。旧入口重放只能证明相应条件的结果。专业示例的验证范围见各自说明。
