# 可编辑模型与交付包

单个物理设计、自由装配、具名整机、曲线、驱动或控制都可直接作为根对象。只在同一份文件需要多项独立内容时使用 `Contents`。打开模型只恢复所选输入，绝不求场、追踪、抽样、调压、解析外部资源或启动软件。文件在仓外。

```python
from dataclasses import replace
from msdesign.components.collector.collector import PlanarCollector
from msdesign.geometry.solids import Cylinder
from msdesign.model_io import Contents, geometry_only, save_model, open_model, save_package

plate = PlanarCollector(Cylinder(.005, .001), grounded=False)
save_model("plate.msd.json", plate)
original = open_model("plate.msd.json")
larger = replace(original, plate=replace(original.plate, radius_m=.006))
save_package("mechanical.msd.zip", geometry_only(larger))
save_package("electrical.msd.zip", larger)
```

## 交付哪些事实

| 需要的内容 | 直接选择 | 缺件的影响 |
|---|---|---|
| 物理尺寸和安装 | `geometry_only(design)`。保留独立输入、结构、已选联动和实际位姿关系，去掉可选电气分配、共用、相锁、发射材料和工况 | 可以继续编辑和投影实体。部件固有的端子规律仍由结构定义。需要接线的操作须显式恢复缺项，不能推断接地 |
| 固定设计及电气 | 直接取已接线的设计。具名工作点先取 `design`，独立电离工况取 `geometry` | 核对接线只需设计。施加电势还要确定全部独立输入、参考电势及时间依据 |
| 安装中的一件 | [提取设计、冻结安装或替换](../assemblies/README.md#设计规则)。已接线的驱动表用 `for_instance(path)` 取工作条件，保留完整通道名和实际供电来源 | 外部提供的电源仍按原名识别。只保留两端都在选中输入内的相锁，不声称具有原整机条件 |
| 一项工况或几个电源 | 独立保存波形、`DriveTable.selected(*keys)`、`Control`、气体、出生或 `FieldAccuracy`。指定目标修订、通道和共同实验时钟 | 独立波形不带父接线。给指定设计使用时重新按明确通道绑定，部分替换用已有驱动表的 `updated`，失配须报错 |
| 调节范围、方法、实际输入、结果或历史 | `Adjustment` 保留明确目标、下限、上限和单位。方法与版本、候选、已落实控制、物理发射、实际出生及结果引用各自命名 | 工作点不代表调整权限。保留调节方法不会自动恢复搜索。结果继续绑定原输入、试次和计算版本 |

`Contents(dict(design=plate, revision="R1", ...))` 的键由交付目的决定。用 `select("design", "revision")` 明确选择整项，`updated(...)` 生成新组合。名称不会裁剪对象内部内容，机械交付先做几何投影。实际研究的选择例见 [MR 设计](../assemblies/designs/dual_stripe_mr_tof/README.md#修改并交付分析器)。禁止把原研究目录、原始日志或整份工作点附到局部交付中。

## 打开、修改和复用

交互选择用 `names, read = read_items(path)` 一次取得 JSON 或 ZIP 内模型的条目与声明类型。单对象用 `read()`，多项用 `read(("design",))` 等显式选择。仅构造本次快照的选中内容，未打开项和附件未经核验。局部修改另存新文件，不覆盖原工作点、不自动沿用旧结果。

- `inspect_model(path)` 读取根键、定义名称与结构版本。`open_model(path, only=("design",))` 只构造所选内容及其引用，用于其他项版本暂不支持的情况。整份小 JSON 仍需解析。缺失引用、循环、重名、非法值或所选版本未知时拒绝恢复。不能用“最新版本”替代。
- 界面用 `parameters(obj)` 取得构造输入的名字、值、类型、英文标签、适用的单位和局部提示。沿输入、序列与映射按需展开模型树。具名设计直接编辑独立输入，实际位置、尺寸、完整轮廓和电势通过原科学接口读取。显示单位转换只发生在界面，文件用 SI。标量、选项、向量、表格、曲线、位姿及引用无需各设一套参数类。
- 一次用 `replace` 或设计的具名方法提交关联变化。构造器检查局部条件。完整相交、接线、场适用性和科学有效性按所需操作另验。禁止用字段字符串执行公式或跨部件操作。自由装配中的共享编辑先用 `uses` 预览。
- `differences(a, b)` 比较独立输入和安装共享变化，返回的序列位置只用于当次展示。稳定目标用安装路径、实体键和通道。改设计另存新修订。沿用[计算复用依据](../../../docs/simulation.md)，按实际作用的几何、供电、精度与运动判断。当前截面相同可复用对应几何计算，保留不同设计联动。共用输入、共用物体、同电源和同波形均须分清。

## 外部资源与独立重开

小模型默认自足。大场图、轨迹、厂商文件及另存的设计用 `Resource(name, revision, size, sha256)` 固定引用。名字是交付包内的相对路径。已受管文件复用已有凭据，首次接收外部新文件才用 `pin(path, name=..., revision=...)`。普通重开不对外部文件做存在性检查、复制或哈希。显式接收一个独立设计副本用 `open_reference(resource, path)` 验证内容后打开。

```python
from msdesign.model_io import pin, open_package
ref = pin("plate.msd.json", name="parts/plate.msd.json", revision="R1")
save_package("parts.msd.zip", Contents({"plate": ref}), files={ref.name: "plate.msd.json"})
items, external = open_package("parts.msd.zip", extract_to="independent")
```

只包含同时被文档引用、被 `files` 明确选中的文件。未携带的引用从 `external` 返回。省略 `extract_to` 只读说明与文件目录，不能据此认定附件字节已验证。解包必须指定新目录，按声明的路径、大小和内容逐件检查后整体发布。外来程序和宏不会在打开文档时执行。原生交付只用经核实的输入，SIMION 先通过 `export_workbench` 生成可移动副本，COMSOL 查明是否内嵌依赖。交付前另在独立目录用原软件重开，核对实际加载设置。最小文档不证明软件可用或模型能满足某项研究要求。

## 维护边界

自由装配 `assembly` 的对象版本 2 明示共用参考电源 `platform`，相对安装 `alignment` 的对象版本 2 明示轴向关系 `opposed`。各自的版本 1 按原来的完整字段读取，分别代表无附加平台、同向安装。新版缺失相应字段拒绝打开。不同局部版本的输入不能混用。

文档仅要求 `format`（当前 `msdesign/1`）、`root` 和 `definitions`。每个对象由稳定的科学类型、局部结构版本和完整构造输入组成。简单值内嵌，同一个对象重复使用才提取为内部引用。不按数值相等合并。内部引用键不充当跨文件科学身份。文件格式版本、类型版本、设计修订与计算版本分别变化。

新增结构时在[科学类型表](definitions.py)明确加入具名数据类，检查是否含电气、工况或资源，按需要声明几何投影并验证真实重开。变更字段意义、单位、结构或恢复规律时明确处置类型版本。禁止扫描模块、执行文件提供的代码、借 Python 路径识别对象或为每个部件另写文件解析器。科学规则留在原模块，模型组织只使用[参数](../store/codecs/parameters.py)和[交付文件](../store/codecs/delivery.py)编解码。
