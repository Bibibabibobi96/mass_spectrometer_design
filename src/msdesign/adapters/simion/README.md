# SIMION 技术入口

包入口按需加载请求构造和轨迹读回。只从已有轨迹选择新的离线观测面时，先查记录覆盖范围。改动原生记录方式、控制或碰撞实体时需重新判断。商业程序和种子 IOB 在仓外，适配器返回请求，调用方交给执行层启动。`executable=` 显式指定程序路径，静态响应、射频扫描和几何转换都使用这一参数。`basis_request` 和 `flight_request` 接收 `run.inputs`。前者同时给出主场文件名，后者只返回一次追踪请求。

| 任务 | 直接进入 |
|---|---|
| 核对已有记录并转换为 SI 观测 | [轨迹提取](trajectories.py) |
| 生成工作文件或核对路径、数值与 Lua 格式 | [请求与命令](requests.py) · [输入编码](inputs.py) |
| 改 GEM、PA、格距、响应电压、区域顺序或排查文件路径 | [电势阵列](potential_arrays.md) |
| 查多路驱动与采样、FLY2、Lua 时钟、记录、穿面、原生停止与完成 | [粒子飞行](particle_flight.md) |

核对[完成凭据](evidence.py)时，场准备须按序各出现一次 Refine 启动和场完成信号。按请求中的电极组数交付整套 PA#、PA0、编号响应与组表，分数表面还须交付 PA-SURF。飞行保留实际载体族、工作台、回调、出生、终态和轨迹。分区响应只在实际进入对应窗口时生成。程序读取证据不改变电压、出生或界面设置。

## 选择几何入口

三个入口均取已安装的独立电极集合。电极编号对应「实例、组名」，同电压不合并组。格距用 m，可给单值或三轴值。整张 PA 只用一种表面方式，未声明栅面不能按无栅处理。仅在确定没有理想栅时传 `ideal_grids=()`。原生入口的几何文本、节点和文件验证各有独立范围。

1. **直接构造。** [native_gem](geometry.py) 返回 GEM 和编号表，给 `origin_m`、`extent_m`、`pitch_m` 与 `surface`。按 [GEM 说明](https://simion.com/info/gem_geometry_file.html)用 mm 表示圆杆端点、盒、椭圆柱、锥台、凸体半空间、截面拉伸、绕轴旋转和刚体变换。布尔组合按填充区域展开，超限停止。对同形通孔延长切除体，避免端盖封孔。直边保留原顶点，曲线只有在明确给出 `deflection_m` 后才可离散。过长轮廓沿公共截弦拆分，不能安全拆分就停止。包络超区也停止。省略栅声明时仅可检查几何。
2. **明确节点或需要理想栅。** [project_grid](grid.py) 将网格节点反变换至基本体、凸体和布尔组合的局部系，按 `unit=gu` 和 `surface=none` 写出。曲线成型、扫掠和外部固定实体不支持节点查询。无 `drives` 时只投影几何。提供时传完整 `DriveTable`，几何可投影不保证波形可执行。缺实体驱动、不同组共节点、实体消失时拒绝。缺电边界时保留几何，拦截场准备。
3. **复杂曲面。** 经明确接受三角近似后，给 [stl_gem](geometry.py) 传已安装的 STL 目录、线偏差、角偏差和核对交付清单 SHA-256 的 `identify` 函数。按 [SIMION STL 说明](https://simion.com/info/sltools_stl.html)直接引用文件，仅减去 PA 原点。默认整套对应，局部转换时用 `mesh_keys` 明列「实例、实体」，交付子集须沿用模型名和成员顺序，其余实体直接写入同一 GEM。核对定义、顺序、组、精度、范围与文件摘要，冻结文件传 `identify=run.inputs.identify`。把投影对象交给场准备以复核文件状态。不能从 STL 推断栅面。

节点投影先检查金属孔，再填[理想栅](https://simion.com/info/grid.html)。`required_bores` 明列必须贯通的「实例、实体」。同形通孔保留孔壁，齐平侧开口切除有效范围内的节点。中心线全空不能代替孔径、斜开口与薄壁检查。栅面必须垂直于一根网格轴、精确落在一层节点上，孔内及两侧邻层须空。按面独立报告孔内节点数，即使与金属共组或保持 0 V 也不能省略。真实丝网、单层栅和通孔的碰撞条件分开验证。

直接构造和 STL 只接受显式的 `none` 或 [`fractional`](https://simion.com/info/surface_enhancement.html)。单层理想栅走节点入口。网格对齐的平板即使指定分数表面也可能没有伴随文件。按实际生成的文件收集，拒绝空文件。原生转换生成 `.pa-surf` 时，[场准备](prepare.lua)保留同名编号阵列、PA0 和响应文件，发布与飞行依赖保留它。圆杆四极的分数表面已用原生 PA0 完成细化、调压与飞行，两份伴随文件均为 310548 字节，四根杆分别识别。其他形体的表面插值误差须另验。

**批处理。** 几何转换、细化和飞行共用 [命令行选项](https://simion.com/info/command_line_interface.html) `--quiet --nogui --noprompt`。关闭进度消息，保留编译诊断、执行标记和真实回调。8.2.0.11 曾在保存 PA# 和加载种子时停住，关闭进度消息后同输入通过。没有进度文字不能判断是否开始飞行，仍按[原生凭据](evidence.py)核对，禁止自动重试。

**场准备。** 向 `basis_request` 或 `prepare_command` 传完整投影和按「实例、组名」指定的电压，含零伏组。直接 GEM 和平板入口均返回文本与组表，节点和 STL 入口保留投影对象。单独的文本不足以核对接线。转换限制见[调压](potential_arrays.md#调压)。

**几何验证。** 用 [geometry_request](grid.py) 构造 `request = geometry_request(run.inputs, projection, executable=...)`。`projection` 是上述任一入口的完整返回值。调用方用 `run.submit(request)` 只运行 `gem2pa`。首次发布前逐层核对 PA 头、格距、自由节点、编号及缺组。节点投影逐点比较，解析或 STL 投影还需按独立形状核对实心区、孔道与边界。单看编号和节点数可能漏掉同组中消失的零件。只复核已有 PA# 用 `verify_geometry(path, projection)`。

在 SIMION 8.2.0.11 上实测，`surface=none` 的实体外边界要用 `within_inside_or_on`。普通 `within` 会向外扩展，EI 的两块极板在 0.2 mm 格距下曾多填 1104 个节点。椭圆柱 `cylinder` 从给定端面向负 z 延伸，必须把起始面放在局部 z 等于长度的位置。否则与锥台取交只剩端面。修正后，EI、RF、倾斜双四极杆和九件对照的独立节点检查均通过。

只取局部真空节点时用 [potential_nodes](regional.py)，传 z、y、x 节点索引及已知的 x、y、z 点数与未缩尺毫米格距。限 x 对称的标量 PA。返回电势 V 和 x、y、z 格距 m。只检查所需节点，不展开全场。

准备请求与飞行请求分开。直接生成请求键或确定 `native_inputs` 时显式传 `identify=run.inputs.identify`。`flight_command` 用 `inputs=run.inputs` 准备独立工作副本。载体及其响应分件须与本次请求绑定的身份相符。`preparation_key` 看实际几何文本、程序、电压与求解条件。扫描同一个基础响应时用 `sweep_inputs` 一次取得种子、载体和程序依据。飞行请求只接收影响运动和原生记录的条件，离线观测面仅交给[追踪和补提取](../../compute/README.md#求场飞行与补提取)。不允许先对一组出生构造请求再替换母群。
