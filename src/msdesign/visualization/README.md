# 视图、图层与选择

## 已有入口

所有仓库生成的图形使用英文标题、轴名、图例、色条、标注和表头。调用者也提供英文说明，原始对象身份保持不变。文档和交互应用的界面语言与图中语言独立。

- [二维空间视图](plots/spatial.py) 使用调用者的坐标轴，`Section` 在初始化时一次设置观察范围与单位。`material` 画给定截面符号，`scalar` 画限于采样范围的色块，`contours` 画指定等值线，`vectors` 旋转实验系矢量到局部平面并按指定比例绘制。`region` 画给定的局部相交多边形。`points` 与 `tracks` 都是投影。每次添加只返回自己的 Matplotlib 图元。
- 参考轨道用设计曲线的 `polyline_m(deflection_m=…)` 得到局部 XYZ，以安装位姿变到实验系。二维用 `Section.reference(xyz_m, label="Design orbit")`，三维用 `scene.reference_mesh(xyz_m)`。每条曲线或截面轴各自传入，默认不闭合。用截面位姿分别变换原点和指定长度的坐标轴端点。沿程截面、理论焦点、实测束腰及误差由调用者给出。二维预测点用 `event="estimate"`，实际样本保留原身份。禁止将弦点当成轨迹采样或据图判断实际过孔。
- 测点预览用 `scene.probe_mesh(positions_m)`，已有场样本时另给 `readings=`。坐标和次序须完全相同。图层保留原始行号 `row`、实验时钟、取值状态、工况、处理方式和已有的 `sample_key`。选点按行号回查同一批原数据，分块时保留块的起点和原排列。界面两侧分别成层。显示插值不填补科学缺测。这里的二维视图 `Section` 与几何中的物理截面按各自模块引用。
- [三维视图](scene/layers.py) 可接现有 Plotter。用 `scene.surface` 接安装后实体，`scene.region` 接覆盖盒，`scene.trajectory_mesh` 接所选运动行。[场显示](scene/fields.py) 用 `plane` 接实际截面位置和标量，用 `grid` 接 xyz 递增轴和对应的节点或单元标量，用 `arrows` 接实验系矢量，`isosurface` 仅使用连续节点值。缺测相邻单元不用于等值面。`scene.add` 返回独立 actor，由调用者统一设相机、色条和渲染时机。
- [粒子行与身份](selection.py) 用 `trajectories(tracks, max_gap_s=…)` 接完整轨迹或明确子集，`snapshot(frames, time_s, particle_ids=…)` 只从指定时刻取在场记录。二者从[运动证据](../tracing/README.md)取得母群和试次，缺少身份时不能联查。用二维散点的原行 `rows.pick(i)` 或三维 `scene.pick_sample(mesh, i, rows)` 回查。跨试次只有明确配对且原母群一致时才能用 `rows.matching(pick, paired=True)`。[stop_table](diagnostics.py) 在单独的表格面板显示已配对终点，横线表示不具备可比的接触状态。
- [时间与分析图](plots/series.py) 的 `history(ax, track, values, …)` 直接接原轨迹，非运动信号才传时间列。沿用追踪层的断点，同刻作用不连线，不完整轨迹只画点。只有确定为保持波形时用 `hold=True`。指定 `origin_s` 后标明相对哪个事件。加权分布用 `profile`，换横轴单位同步换算密度。已分箱二维图用 `density`，按 x、y 顺序给边界和格值。稀疏接受图用 `acceptance` 并注明上下界。一般散点、沿程曲线和误差棒在 `style.axes` 设置的坐标轴上用 `scatter`、`plot` 和 `errorbar`，调用者提供已算好的结果与单位。

```python
from msdesign.visualization import style
from msdesign.visualization.plots.spatial import Section

# frame、u、v、ex、box 与 rows 由调用者按同一组实际证据提供。
fig = style.figure()
panel = Section(fig.subplots(), frame, u_limits_m=(u[0], u[-1]),
                v_limits_m=(v[0], v[-1]), title="Field and projected tracks")
scale = style.Scale("Ex (V/m)", (-1000., 1000.), "signed")
field = panel.scalar(u, v, ex, scale=scale, label="Field")
edge = panel.region(box.section_m(frame), role="active", label="Active region")
paths, isolated = panel.tracks(rows, label="Projected samples")
fig.colorbar(field, ax=panel.ax, label=scale.label, extend="both")
edge.set_visible(False)
```

三维可直接接现有窗口。下例离屏画一个已经选好的实体，复用同一批运动行。需要桌面交互时换用调用者的窗口和重绘时机。

```python
from msdesign.visualization import scene

# key、vertices_m、triangles 来自一个已安装实体的表面离散。
view = scene.plotter(off_screen=True)
try:
    metal = scene.add(view, scene.surface(key, vertices_m, triangles),
                      label="Electrode", opacity=style.OPACITY["interior"])
    paths = scene.add(view, scene.trajectory_mesh(rows), label="Recorded paths")
    view.reset_camera()
    image = view.screenshot()
finally:
    view.close()
```

## 怎样叠加

一张图的坐标系、观察平面、时间基准、尺度、相机、标题、图例和色标布局由调用者统一确定。每层只添加本层图元，交回能单独显隐、更新、调整透明度、拾取和移除的对象。不得清空别层、接管窗口、重置视角或全局绘图环境。二维用调用者的 Matplotlib 坐标轴，三维用 PyVista，必要时直接用 VTK。图形依赖按需加载。

- 固定一个观察空间后，按数据逐层添加。几何、场、节点、粒子、事件和精度区域均可单独、重复、换序显示。不限定组合清单。每个实例、每个场来源、每个加密区按实际观察需要独立控制。显示顺序不决定取场优先级，隐藏碰撞网格不改变判碰。
- 保留每层实际来源和原有坐标。统一到指定观察系，位置按位姿变换，矢量只旋转。空间视图默认等比例。截面、带厚度选区、投影及放大倍率要可辨认。原始 SI 量只在显示时换单位。弯道按给定支路、沿程位置和横截面方向定位。
- 允许并置不同工况、试次、精度或时刻，明确各自标签。若需同图配准，须给出能确定的空间或时间关系。没有这种关系时可并排联查，不能按数组行号、相近位置或同名对象强行重合。同图展示不构成逐点差值或因果判断的依据。

## 各层应表达什么

| 对象 | 显示约定 |
|---|---|
| 几何 | 区分实体电极、其他真实零件和辅助区域。设计、求场、判碰与显示离散分别表达。按实例区分同压实体，明确透明栅、出生区和计时面的用途。显示网格不能用于精密测量 |
| 场与加密 | 按需展示点、线、沿程、截面、局部体积和时序。标明节点或单元、物理量、分量和时刻。请求区、实际网格、可信区、选用区与实际取场证据分别显示。保留有效零值、实体、域外与缺测的区别。场线注明时刻与示意性质，不能代作粒子运动 |
| 粒子 | 分开显示出生、当前快照、轨迹、过面、作用、产生与终止。区分原生报告、程序控制、连续模型和事后估计。保留真实终点与冲突证据，缺口、同刻作用和不同飞行分段 |
| 统计与对照 | 显示已经计算好的分布、相空间、误差、时间及沿程曲线。保留原母群、分母、权重含义、不确定度和筛选依据。区分总体、选中与实际绘制的数量，抽稀不改变统计 |

## 选择与时间

按装配、实例、实体或具名表面，按母群、粒子 ID、追踪试次及样本，按有向过面序号或按候选和实际评价回查。组名、屏幕编号、重建的网格下标均不能代替身份。点选线段内部只说明所选线段，除非另有依据，不能声称命中一个实测样本。聚合图只有保留成员关系才能反查个体。

固定对象、固定事件、固定成员和随时间变化的条件选择分别处理。例如跟踪触发时 IP 内的成员，应冻结当时的身份。观察当前占据则使用各时刻对应结果。跨试次联查须有明确对应依据。

气浴和储存研究直接联查以下数据。按试次、原母群、粒子 ID、事件序号和实验时刻选行，空间量同时给出坐标系。图层只接收已选数据，界面操作不重新求解。

| 视图 | 对应数据与限制 |
|---|---|
| Gas Distribution | 选定物种的数密度、温度和流速，显示分界及缺测，显式真空与未覆盖分开 |
| Collision Events | 事件时刻、位置、入射和出射状态。只有累计计数时不画推测的碰撞点 |
| Energy Balance | 动能差、实际电场做功、碰撞能量交换及残差。各分量有独立证据才拆分 |
| Cooling History | 同一成员及原母群的动能、随机分量和分位数，注明气流参考系与权重 |
| Trap Potential | 指明实际电势切线、工作阶段和电荷。局部二阶估计与实测轨迹分层 |
| Population History | 按区域和时间查看占据、保持及去向，联查指定时刻的成员，区分观察截止和确认损失 |
| Extraction Timing | 观测、可用、指令、生效分别标时，核对实际电极及对应的已接受运动 |
| Beam Quality | 以同一观察面、方向与穿越序次比较位置、角度、能量和时间，标注原分母和有效样本 |

同一时刻的图按实验时钟对齐。年龄、相对事件时差和动画播放时间各自标明。区分未出生、有记录、缺测、已停止与尚未计算。复用追踪层的状态与连续区间，禁止另建运动模型、自行插值或为播放改变积分步序。`Section.tracks` 分别返回线和孤立点图元，缺少时为 `None`。孤立点用 `rows.pick(rows.isolated[i])` 回查，三维使用同一批原始顶点。

- 过面用 `crossings(observation, plane=…, direction=…, crossing=…)`。沿用记录中的实例、面、方向和原穿越序号。改变已选范围须从原观测重选。电离等其他事件用 `events(origin, …)` 给出来源、范围与原始事件序号。取子集用 `rows.points(indices)` 保留原身份，只画点。接受图点中第 i 个多边形时，用 `result.sample_cells == i` 取原母群成员。候选散点按该次绘制顺序绑定候选与评价的原始键，重排或换帧时一起替换，丢弃旧视图的回调。
- 播放前用 `Snapshots.from_motion(result, times_s, …)` 取所需帧。`snapshot` 与 `frame_summary` 共用 `Snapshots.time_rows` 精确定位时刻，后者统计整帧，空帧也保留原因。点选帧的 `evaluation` 区分记录、插值、解析和稠密输出。将当前 `snapshot` 的 `position_m` 经 `panel.project` 传给原散点的 `set_offsets`，把同一行集的 `scene.trajectory_mesh` 交给原三维图元的 `mapper.dataset`，时间竖线按本轴单位更新。零在场时清空相应图元。若首帧为空，`scene.plotter` 已允许空网格，外部窗口可设置自己的 `view.theme.allow_empty_mesh`。颜色随帧变化时同步替换色值。一次更新后统一重绘，保留原相机、坐标范围与固定色标。
- 时间、身份、截面、相机和色标分别选择是否联动。共用相机只在同坐标同尺度的空间视图之间进行。保存布局只需视角、图层显示条件与科学数据引用。更换设计后旧窗口仍绑定原版本和试次。

## 共用样式与成本

[共用默认值](style.py) 一处定义。优先采用默认值，再选用途尺寸，最后显式调整单层。类别按完整顺序映射颜色，隐藏后不重排。量值用有序色标，有符号的差值以零为中心，相位用循环色标，身份和事件用分类标记。科学区别同时用线型、符号或文字表达。对照默认同量同尺度，独立色标标清归属。不同物理量不能合用一根数值色条。禁止从多层半透明混色反读数值。多场优先一层填色，其余用线、箭头或并排图。色标截断须标明。二维默认由场、材料、网格、区域、矢量、轮廓、运动、事件到高亮。三维默认正交投影，保留遮挡，穿透显示须标注。

诊断标题说明关键工况和对照对象，报告图注给出试次与范围。按物理顺序共用图例，连续量标单位，选中对象单独高亮。以英文区分 Experiment time、Time of flight 和相对事件时差。原始编号和单位符号不翻译。对数轴须交代非正值，局部放大须标出观察范围。三维用右手系并标明方向。默认不透明度见 `style.OPACITY`。

只传当前需要的数据。调用者从已有存储入口按粒子或局部范围取数。只需稀疏点云时给 `trajectories` 指定 `point_stride`，转换前按连续段抽点，保留每段首尾、跳变两侧及原样本号。记录不完整时全部作为孤立证据保留。抽点不会减少已发生的读取。缺测用 NaN 或显式掩码，实体和域外按原状态分别加层，禁用零值填补。

三维拾取实体从网格 `user_dict` 取 `instance` 和 `body`，由调用者绑定装配版本。引用原名与英文图例分开。显示转换不修改共享输入。多个窗口可共享只读表面，变换用各自图元的位姿，不能原地改共享网格。会话可有限缓存可重建的图元，结束时释放，不预制多套场图或完整轨迹副本。

## 已核对范围

- 重读 B8.1 双四极杆 `74ff4c0ad9b1` 与 `e058d39cb3b5`。107 号的 SIMION 网格停止、COMSOL 冻结和 SIMION 弦段估计分别为 448.203、426.102 和 426.036 ns。同步显示时仍保留三种依据。另用 `f9e5de9a1bec` 与 `c4c1b6362762` 的 125 个同位置静电场探针核对分量、截面方向和共用色标。这些是显示验证，未改变原判碰结论。
- 已在同一临时桌面窗口嵌入 Matplotlib 与 PyVista，核对点选、三维拾取、修改输入后旧试次归属及 461 个实验时刻的更新。用 2 ns 原间隔上限重读上述两试次的 1,193 和 784 个样本，位置、速度逐项一致。两者在 390 ns 都只有 107 号有位置，其余三粒已停止。460 ns 四粒都停止，未确认吸收，空帧清除在场点。正式工作台、远程渲染、异步任务和长时间交互运行未验。
- Windows 独立进程，PyVista 0.49.3、VTK 9.6.2，900 × 600 离屏。合成直线轨迹 1,000 条，每条 1,000 点。完整路径峰值工作集约 665 MiB，逐段每百点取一并保留首尾后约 510 MiB。两者都读完全部记录。关闭完整视图并释放对象后进程仍约 498 MiB。只看单条时先按 ID 读取。同机合成场图 192 × 192 × 128，按 64 × 64 × 2 局部读取只交付 192 KiB 三分量数值。性能只作量级参考，不设为门禁。
