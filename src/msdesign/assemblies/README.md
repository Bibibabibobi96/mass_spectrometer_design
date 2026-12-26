# 装配

混合装配中，明确没有电极和电势输入的部件，其 electrodes 与 wiring(instance) 均为空元组。全装配均无电势输入时 wiring() 同样返回空元组。缺失接口或有电极却返回空接线仍报错。外加磁场独立指定，不能从电势组推断。

## 设计规则

`as_assembly` 将单件、具名设计或自由装配用于相同的安装操作。单件默认实例名为 `part`。用 `datums` 取局部基准，子装配基准沿安装路径限定。`frame("left", "guide/exit")` 和 `frame("left/guide", "exit")` 取到同一已安装基准，前者可直接使用对齐时的相对名称。按安装顺序提取 `ideal_grids` 和 `required_bores`。需要电气交付时用 `electrical(name)` 同时核对电极、透明电边界和接线组。无波形时也能用接线的 `input_order` 和 `describe` 查独立输入与增益。对齐、时序或供电可以涉及非相邻部件，使用位置和物理条件决定模型是否适用。

自由形体用 [Part](../components/part/part.py) 安装一个或多个独立实体。纯机械件显式设 `mechanical=True`，不得参与电极交付。导体缺组时只允许机械操作。给定组后，默认直接输入；显式空增益表示固定偏置，零偏置时才是固定地。多个局部输入按增益连接，跨件共用只接公开输入。相同电压不能用于推断共用或合并实体。

只组合两件时直接给安装项。每个 Mount 由局部稳定标识、具体不可变部件设计或子装配、局部到父级的刚体位姿组成。Assembly 只要求安装项，按需加跨实例固定接线和同步。从明确标识生成完整身份。展示顺序、软件编号和粒子路线都不参与。重复安装同时定位电极、通道、观测、控制及局部区域。共用一个真实探测器就只安装一次。内部固定关系保留，外层只绑定公开输入。不同位置共享不可变设计，默认独立控制。

固定坐标直接给位姿。固定间距用两个具方向的参考系和偏移重建，重复设计用具名函数。各级位姿只施加一次。无端口、往返和分叉均可，安装层次不规定路线和终止。改变联动参数时重新调用对应构造函数，不同时维护间距和位置。移动装置不自动复用场。共同实体、边界及跨件加密由具体设计给出。稳定独立结构才建部件，不为每个虚拟截面建部件。

`Mount` 安装不可变的实体设计、具名设计或自由装配。具名设计的 `assembly` 属性只按固定输入展开安装。工况用 `design` 引用完整设计，按实际条件提供 `drives`。`design_inputs` 提取设计和独立输入，带接线时必须匹配安装，不允许用第二套供电覆盖工作点。脚本和界面使用同一判断。

具名子装配可公开自己的 `frames`，内部各部件的基准仍按安装路径访问。`envelope_m` 汇总机械实体和理想栅的保守包络，不能据此判定实体相交。相对安装用 `Alignment("first", "exit", "entrance", gap_m=.01)` 引用同级先声明的实体及两个局部参考系。修改前件长度后自动重建。需要冻结位置时用 `extract("branch/second", installed=True)`，它给出合成后的 `Mount`。省略 `installed` 只取局部设计。`uses(design)` 列出共享该定义的自由安装路径。`with_part(path, new)` 只改一路，明确 `shared=True` 才改所有共用该对象的安装。`detached(path)` 原位解除该支与其他安装的设计共享，保留分支内部共享、位姿和固定供电。新增独立副本用 `independent_design`。`differences` 区分数值变化和共享关系变化。具名设计从自己的独立参数修改，不能绕过装配规律替换派生子件。

目标基准的 +Z 决定间距正方向。默认两个 +Z 平行，`opposed=True` 在滚转后的局部 Y 轴再转半圈，保持右手坐标。相向电子枪和收集器按实际工作面选方向。改名用 `renamed(path, local_name)` 连同逐级参考系、共用输入、相锁与平台一起更新。外部工作点按同一 `renamed_path` 规则改通道键，不能按相似名匹配。

`geometry_only(design)` 交付可编辑几何，按原设计身份保留共享。只有全部输入都可原样交付时才声明 `geometric_inputs_only = True`。混合设计实现 `project_geometry(project)`，自己去掉非几何选项，对混合子设计调用 `project(child)`。工况只投影其设计，未声明的对象拒绝投影。新增结构无需改公共分派或让文件模块识别具体设计。

`solids(name)` 只投影实际实体，供机械查看和 STEP 交付。`shared=None` 表示未交付装配接线，空元组表示明确无跨件共用。保留安装工作条件用完整驱动表的 `for_instance(path)`。

设计保留层次，使用时只提取所需事实。完整装配共同求场，从原始出生和统一时钟连续追踪。禁止子装配间重置、拼场或将预飞成员当成正式母群。电气对应见[电势与驱动](../fields/theory.md#谁给通道和电压)。

## 安装和取用

`body_members` 按物理安装顺序列出已有实体，纯参考模型可以为空。几何交付用 `solids(name)`。两处基准的 `Placement.separation` 返回原点距离、两根正 Z 轴的夹角和平行 XY 面的距离，面不平行时末项为 `None`。它不判断机械干涉。

`platform=(实例路径, 电源名)` 在本装配完成共用和相锁后，通过 `Wiring.referenced_to` 给所有电势组加同一平台电势，包含相对该平台接地的组。路径必须落在装配内，名字不能占用已有输入或电势组。只浮动一部分时设在对应子装配。未接完的电路用 `Wiring.preview` 查能由现有输入唯一确定的组，缺输入的组不返回。正式交付须对完整接线调用 `bind`，不得把局部预览冒充完整电路。

```python
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.multipole import round_rods
from msdesign.geometry.placement import align
from msdesign.fields.drive import RFDrive, StaticDrive

q = round_rods(2, .002, .001, 0., .01)
pose = align(q.frames["entrance"], q.frames["exit"], gap_m=.002)
pair = Assembly((Mount("first", q), Mount("second", q, pose)),
                shared=((("second", "rf"), ("first", "rf")),))
geometry = pair.layout("pair").electrode_geometry
table = pair.wiring().bind({("first", "rf"): RFDrive(100., 1e6),
                            ("first", "dc"): StaticDrive(5.),
                            ("second", "dc"): StaticDrive(-3.)})
```

[Mount 和 Assembly](assembly.py) 中省略位姿表示局部系和父系重合。局部名字不得含斜线。父级再次安装时按 `left/first` 等完整实例名使用 `instances`、`frame(instance, name)`、`refinements(instance, ...)`。对齐以目标参考系的横向偏移、轴向间隔和绕前向轴的转角确定。`layout(name, electrodes=False, planes=True)` 只取观测。`births(instance, local)` 仅将原始局部源转到实验系，粒子 ID、母群和时钟由实际出生给定。向整个装配取某项能力时每件都要有明确结果，已知没有相应实体可返回空元组。仅需个别实例时直接取其设计和位姿。固定连接用从输入、主输入的有序对，主输入在父级仍可见。独立相锁用 `locks`。重复使用时保留原约束，禁止父级穿过子装配改写内部连接。固定接线的作用范围与场解是否适用分别核对。

## 测量位置和参考路径

部件按实际尺寸提供 `frames`、`planes` 和补充的 `measurement_sites`。用 [sites](measurements.py) 读局部基准。具名观测面在 `Section.aperture` 中保留截面坐标下的完整孔形，装配时连同圆环内径、矩形宽轴一起随动。只有参考半径的基准可用于定标，不能据此推断实体孔壁或粒子已经通过。

| 要保持的关系 | 保存或调用 |
|---|---|
| 实验室固定位置 | 直接给 `Section` 或保存 `binding.resolve(design)` 的结果 |
| 随整个安装实例移动 | `Location(instance, family, offset=...)`。偏移在局部系给定 |
| 随电极、分段或孔口联动 | `locations(design, instance)[key]`，按需要用 `replace` 改局部偏移和 `radius_fraction` |
| 随设计轴线或弯道移动 | `Location(instance, family, fraction)`，比例为沿程弧长分数。方向沿设计标架，反向访问另记 |

独立部件的默认实例名为 `part`。只选原成员就保留各自的绑定。需随结构重选时重新调用 `locations(..., group="segment")` 等并用 `site_changes` 比较两次已解析的同实例集合。实例改名显式调用 `renamed`。部件族改变、基准消失或分段关系改变时停止使用原引用，禁止最近邻替代。无名曲线的编号只表示有序结构中的站位，若重排了同型段且要跟踪原实体，需另给物理基准或冻结坐标。

```python
from msdesign.assemblies.measurements import Leg, locations

exit_site = locations(design, "guide")["exit"]
entry_site = locations(design, "lens")["entrance"]
gap = Leg(exit_site, entry_site)
midplane, = gap.sections([0.5], design=design)
```

上例指定直线间隙。`follow=True` 沿同一实例的两个弧长站之间取位。另给局部 `Centerline` 和起始横轴时以起点标架安装该曲线。设计可没有路径，也可提供多条有物理依据的局部路径，例如电子枪两孔间的 `optical_axis`。明确选择的有序段可重复，可不相接。未知过渡留空，禁止根据安装顺序、邻近位置或两个端点推断转弯。路径不改变物理场、释放或控制。预飞导出的路径保留原工况和轨迹依据，冻结或显式重新生成。同一截面的往返由真实方向、参考事件、访问次序、粒子和时钟区分。

部件的 `dict(part.suggested_metrics)[purpose]` 及组合模型的局部建议只给研究候选。研究选择或增减指标、指定目标与限值，报告结论仍须有相应证据。专业公式归原科学模块。用已有模型 `Contents` 按需保存绑定、冻结截面、路径和所选指标键及参数。选择性传递不携带可执行函数，未附设计时须先提供相符实例才能解析绑定。打开、预览、切换图层均不发起求解。

## 组合光学

先按光学问题给出作用区边界、参考粒子、基底与能量。已知中间为无场漂移且各段互不干扰时，单平面近似可以按 `first.then(drift(gap_m)).then(second)` 传播。两个部件绕轴相对转动、偏心或存在耦合时，先把位置和矢量各自换到共同截面，不能按同名横轴直接相乘。偏转的安装中点与设计轨道半径分开给定。电扇形的总能量变量与磁扇形的动量变量需先基于实际静电势、物种和参考动能换算。

例如四极杆接三环透镜，实际安装两件并一次取出全部电极。给各自的固定接线绑定电源和时序，在共同场中从出生追踪到收集极。保留四极杆两端、透镜前后和收集极前的观测。另放不截掉外侧轨迹的诊断面。比较[实际通过和近轴响应](../analysis/theory.md#从实际运动检验一阶关系)时保存入射相位、两方向位置和斜率、耗时、首次接触与成员。不得在透镜入口重新释放或用轴对称近似代替这段共同场。偏心安装的零场对照见[组合试验](../../../tests/test_optical_passage.py)。

## 何处维护

- 具体结构、实际参照和专业角色由 designs 下的具名设计维护。参数变体和扫描点不建目录。稳定内部约束不能在重复安装时丢弃。
- 只有确实跨件的科学关系才进入 models。明确参与的物理量、假设、独立依据和失效范围，模型不依赖具体设计。先求参数再构造装配，或取实际安装事实再调用模型。
- 公式、设计、工况、场、实际运动、统计和最终结论分别判断复用。旧入口重放只能证明相应条件的结果。专业示例的验证范围见各自说明。
