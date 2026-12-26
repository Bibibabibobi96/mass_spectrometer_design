# 三维模型交付

外部 STEP 用 `source_members(path)` 读取装配中的原始成员名和位置，重名拒绝。引用使用 `ExactSolid`，通过 `external_members` 可检查布尔工具和局部位姿中的嵌套依赖。调用者显式核实来源和版本，引用本身不读取文件，也不从 STEP 猜测参数或电极功能。

**默认一份具名装配 STEP，每个电极独立。** 单个部件和整机共用[导出入口](step.py)与[文件规则](exchange.py)。实体按「模型 / 安装实例 / 实体」命名。电势组按「实例、组名」识别。两组四极杆即使同一时刻全部接地，仍有八个实体、四个组。扫描电压或更换波形无需重建几何。

未提供接线时，`export_step` 和 `cold_read` 接收 `Assembly.solids(name)` 给出的 `BodySet`，包内组名留空并标记 `mechanical_bodies`。不补零电势或虚构电势组。场适配器仍只接受具有电气身份的投影。

下列模式只改变文件组织，都遵循[公共几何的交付范围](../../geometry/README.md#判定几何用途)。

| 用途 | 选择 | 交付内容与代价 |
|---|---|---|
| 自查、看总装或只需 CAD 文件 | 默认 `mode="assembly"` | 一份 `.step` 或 `.stp`，一次打开可见相对位置。文件内不提供独立的接线表 |
| 给机械工程师或 COMSOL 同事 | `mode="package"` | 新目录下的 `assembly.step` 和 `geometry.json`。收件人可逐件核对。软件未必自动保留层级或读取索引 |
| 逐件改造、分别分发或导入器无法区分实体 | `mode="parts"` | 交付包另加 `parts/instance_…/body_….step`。保留安装坐标，文件较多。导入总装或全套分件二选一，勿重复叠放 |

沿用旧仓[单反射 OA 总装](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/single_reflection_oa_tof/docs/CAD.md)和[倾镜 MR 逐件交付](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/CAD.md)的不同用途。后一例有 40 个独立电极，不能按电压合并。它是历史依据，新仓通用入口尚不能生成该曲面镜组。

## 导出和重开

只需在内存中取表面时，给 [surface_meshes](exchange.py) 一组 `placed_solids` 或其中若干具名实体，显式给线偏差 `deflection_m` 和角偏差 `angle_rad`。逐件返回安装身份、实验系 m 顶点和从 0 开始的三角形索引。以绝对线偏差在独立副本上离散，不复用原件缓存或写中间文件。内核完成后仍按原要求[核对每个面与边的离散](https://dev.opencascade.org/doc/refman/html/class_b_rep_tools.html)。例如锥孔的面偏差可能超过设定值。未通过时逐次减半生成参数，最多细化三次，仍不合格就指出实体并停止。三角形编号不代表 CAD 面，内核报告也不能替代独立的几何误差测量。

安装可选依赖 `python -m pip install ".[cad]"`。公共输入用 m，导出坐标数值用 mm。只接收[独立电极集合](../../geometry/README.md#电极与投影)。选择已存在的仓外父目录和未占用的目标名。

```python
from pathlib import Path
from msdesign.assemblies.designs.coaxial_oa_tof import coaxial_design
from msdesign.adapters.cadquery import export_step
geometry = coaxial_design().layout.electrode_geometry
export_step(geometry, Path.home() / "oa_sr", mode="package")
```

导出拒绝无效体、多体共用一个标识及体积干涉。另开进程从原始参数重建设计，重读交付物。

```python
from pathlib import Path
from msdesign.assemblies.designs.coaxial_oa_tof import coaxial_design
from msdesign.adapters.cadquery import cold_read, geometry_relations
geometry = coaxial_design().layout.electrode_geometry
solids = cold_read(Path.home() / "oa_sr", geometry)
print(len(solids), geometry_relations(solids, cross_instance_only=False))
```

按完整层级名匹配，再核位置、体积和形状双向差。目录还检查索引和分件。索引给出单位、坐标约定、原始实例与实体名、STEP 路径、电势组及可选文件名。`scope` 为 `solid_electrodes_only`，不包含工况、实际电压或求解结果。螺旋灯丝同样走此入口，另核手性与通孔。

[构造实体](solids.py) 时，样条直接传控制点、次数、节点和重数。外部固定实体须在导出和读回时同时提供 `sources={(source_id, version): step_path}`。由调用方先核实来源版本、单位和坐标，适配器按完整成员路径匹配，保留文件中的安装变换，同次构造按需读取一次。此映射不能证明任意文件符合该版本。

`geometry_relations` 默认只查跨实例关系，传 `False` 同查内部。输出依次为干涉、接触、最小正间隙及对应实体。按安装后的精确形体建立保守包围盒，独立于显示三角网。只有盒间距严格大于已经量出的最小正间隙才排除该对。相交、相切和等距候选仍按实体精确检查，保留原有顺序。CadQuery 2.8 的示例文件头为 STEP AP214。独立进程重读旋转平移后的 OA 单反射示例总装与分件，匹配 10 个实体、2 处接触，无体积干涉，最小正间隙 3 mm。接触是否允许取决于装配与电气条件。重读容差不代表加工公差。

## 查询复杂实体

`measure_solid(shape)` 从一个已安装的实体提取 SI 包络、体积和形面依据。只有全部面都由 [geomType](https://cadquery.readthedocs.io/en/latest/classreference.html#cadquery.Shape.geomType) 识别为平面、圆柱面、锥面或直线拉伸面时才确认有直母线。一般样条面及未知面保留为未确认。复用已有实体即可，不必为测量另存 STEP。

[空间查询](queries.py) 直接复用 `placed_solids` 或 `cold_read` 返回的已安装形体。输入点、长度容差和 `bounds_m` 输出用 m。`contains` 排除边界，`section` 按点和法向返回全部截面并保留内孔，`face_at` 用已知表面点定位唯一面，未命中或同时命中多面即拒绝。返回的 CAD 对象仍用 mm，面积、体积换算到 SI 分别乘 10⁻⁶、10⁻⁹。一个定位点能确认一个面，不能据此把整个零件设成发射面。

## 收件人怎样使用

- **机械设计**　用 [SOLIDWORKS 支持的 STEP](https://help.solidworks.com/2026/english/solidworks/sldworks/c_import_export_file_information.htm) 核对单位、基准、安装方向、孔和间隙。需要持续改型时在机械端维护原生零件、装配、配合和图纸。不能假定 STEP 传递了参数历史、材料、公差及可制造性。若导入有缺陷且有可靠的直接导出器，可另验 [Parasolid](https://help.solidworks.com/2025/english/SolidWorks/sldworks/c_Parasolid_Files.htm)。本入口未输出该格式。
- **COMSOL**　有相应 CAD 导入许可时，按[官方导入说明](https://doc.comsol.com/6.4/doc/com.comsol.help.cad/cad_ug_cad_import_repair_defeaturing.5.05.html)启用单独对象选择。按名称、位置和孔径核对修复及最终建域后的对象和边界，再按组绑定工况。不能依赖易变的域号、颜色或导入顺序。内部已有直接几何投影的计算无需绕经 STEP。
- **SIMION**　已有 GEM 或 PA 优先沿用。确需 [SL Tools 导入](https://simion.com/info/sltools_stl.html) 时，另调 `export_stl(geometry, directory, deflection_m=…, angle_rad=…)`，从安装后的实体直接生成每电极一份二进制 STL 和独立索引。用 `electrode-%.stl` 批量导入。各文件使用同一原点、方向和 mm 尺度，STL 本身不声明单位。文件编号用来区分电极，按索引重新绑定实际电势组和驱动。按最薄壁、最小间隙及 PA 格距选弦偏差和角偏差，再核网格化后的连通、孔和间隙。该入口只处理通用实体电极，不含理想电边界，不生成 PA。

原实体包络从 CAD 曲面独立测量，排除三角网格缓存及其额外余量，导出前后读数应一致。导出时 `verify_stl` 一次读取核对二进制长度、有限坐标、退化三角形、边闭合、朝向、有向体积与包络，同时生成内容摘要。索引绑定实体定义、安装位置、电势组及两项离散条件。包络误差在限内不能证明每个曲面点都满足同一误差，孔壁和小间隙仍须按用途另验。

已用 COMSOL 实际导入 STEP 灯丝分件，用 SIMION 实际转换 STL 灯丝和旋转安装的 EI 电极。只核实几何与对应关系。SOLIDWORKS 导入、加工适用性和场解仍待验。
