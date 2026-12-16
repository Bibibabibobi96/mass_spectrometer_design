# 按任务找知识与实现

先在第一张表选任务，再从第二张表取所需的专业入口。按选好的顺序只读相关章节。已明确输入、可用能力、适用限制和判断依据就可以停。只查参数含义可直接看实现的签名与说明。

## 先选任务

通用说明按需选用　[总体架构](architecture.md) · [开发原则](development.md) · [研究与计算](simulation.md) · [科学验证](validation.md)

| 任务 | 阅读顺序 | 何时再多读一步 |
|---|---|---|
| 讨论架构、划分职责 | 总体架构 → 受影响的专业入口 | 核对已有能力才查实现，判断已验证范围才查证据 |
| 新建、扩展研究或跨研究复用 | 总体架构中的「研究入口负责什么」→ 开发原则中的「何时将能力移出研究入口」 | 只需重用已有结果时查「数据归属与共享」，改科学定义时查负责的部件或装配 |
| 设计一次计算 | 研究与计算中的「单次计算的输入与输出」→ 对应科学能力 | 只选或搭配条件看「怎样组合工况」，处理大文件看「结果如何保存和读取」，定接口看开发原则中的「计算输入和返回值的写法」 |
| 选用或保留具体设计、标准工况 | 总体架构中按需选「具体设计与安装实例」或「参数关系与默认值的归属」→ 负责的部件或装配 | 改后需要长期保留或恢复旧版时看研究与计算中的「修改参数与恢复工况」 |
| 定义参数、联动关系或默认值 | 总体架构中的「参数关系与默认值的归属」→ 对应科学模块 | 改接口查开发原则中的「输入按需分组」，改结构查「部件设计的表达方式」 |
| 定义物种、准备或复用粒子 | 物理模块选「怎样确定物种」，粒子模块按需选「怎样表达粒子与母群」或「从粒子源得到实际出生」 | 专业发射规律查对应部件，跨工况配对查总体架构中的「身份与对应」 |
| 追溯原粒子、次级粒子或外部编号 | 粒子模块按需选「粒子身份与出生版本」或「粒子来源与产生事件」 | 涉及软件重编号查对应适配器，涉及反应查相应物理模型 |
| 合并权重、重新加权或控制随机抽样 | 粒子模块按需选「权重含义与合并」或「随机样本与重放」 | 判断受影响的计算查研究与计算中的「本次修改需要重新计算吗」 |
| 决定记录和保留哪些数据 | 研究与计算中的「记录内容与长期保留范围」→ 相关专业或研究中的具体约定 | 涉及结论能否成立时查科学验证中的对应证据要求 |
| 判断已有数据够不够、缺什么 | 科学验证中的「现有信息能支持什么结论」→ 有缺口再查研究与计算中的「信息不足时怎样处理」 | 判据归属查开发原则中的「判据写在哪里」，实际补提取查计算中的「求场、飞行与补提取」 |
| 确定数据归属、复用或配对 | 总体架构中按需选「数据归属与共享」或「身份与对应」→ 对应科学模块 | 判断改参后能否复用查研究与计算中的「本次修改需要重新计算吗」 |
| 设计物理量或变更保存格式 | 总体架构中的「物理量与保存格式」→ 对应科学模块 | 核对内部读写查存储与复用，涉及厂商文件查相应适配器 |
| 判断何时改动计算框架 | 开发原则中的「计算框架何时开始重构」 | 用实际研究核对受影响的调用和证据 |
| 设计或扩展部件的表达方式 | 开发原则中的「部件设计的表达方式」→ 目标部件 | 涉及多个实例的放置或协同时查总体架构与目标装配 |
| 修改实现、增加能力 | 总体架构中相关职责 → 开发原则 → 负责模块的实现 → 直接调用者 | 公共语义改变时查受影响的其他调用者 |
| 补充知识、调整文档 | 开发原则中的「知识更新」→ 对应正文 | 新增或移动入口时更新它的上级导航 |
| 研究单个部件 | 目标部件 → 所需模型或理论 | 只改尺寸先看几何约束，改变驱动或粒子条件再查相应物理关系 |
| 组装仪器或连续飞行 | 相关部件的局部条件 → 目标装配 → 具体研究 | 变动影响其他部件时查场覆盖、耦合和共同时间基准 |
| 表达运动或处理追踪事件 | 追踪中按需选「怎样表达运动结果」「事件发生后做什么」或「终止判读」 | 定专业条件再查部件或装配，计算窗口或最终传输率再查分析 |
| 改参、扫描或优化 | 研究与计算中的「修改参数与恢复工况」→ 涉及多组候选时看「参数扫描、迭代与组合优化」→ 目标研究 | 准备重算先看「本次修改需要重新计算吗」 |
| 保存一次计算 | 研究与计算中的「把第一次计算保存下来」→ 目标研究 | 核对已有读写能力查存储与复用 |
| 预飞后控制重放 | 研究与计算中的「怎样划分一次计算」→ 目标装配的触发和重放条件 | 只跑离线示例直接看「RF → IP → MR 联合离线示例」，判断控制效果再查科学验证 |
| 利用已有观测重新统计 | 研究与计算中的「重读已有观测」→ 分析 | 观测不足再查提取，母群或终态不明再查粒子与追踪 |
| 从已有工作点继续 | 目标工作点 → 计算中的「从工作点继续」 | 资产或试次不明查存储，确需启动再查执行与相应软件 |
| 判断结论、收敛或误差 | 科学验证中相应对照 → 负责该现象的专业页证据 | 有分歧时沿物理过程定位第一处差异 |
| 排查软件故障 | 相应软件 → 命中的专题 | 触及原件、资源或试次再查存储或执行 |

## 按问题选专业入口

| 涉及什么 | 只选需要的部分 |
|---|---|
| 粒子与统计 | [物种、能量和碰撞](../src/msdesign/physics/README.md) · [出生、ID 和权重](../src/msdesign/particles/README.md) · [传输率与分辨率分析](../src/msdesign/analysis/theory.md) |
| 建模与传播 | [几何、位姿与电极](../src/msdesign/geometry/README.md) · [场响应与驱动](../src/msdesign/fields/theory.md) · [追踪、事件与终态](../src/msdesign/tracing/README.md) |
| 结果与运行 | [计算与恢复](../src/msdesign/compute/README.md) · [存储与复用](../src/msdesign/store/README.md) · [执行、资源与试次](../src/msdesign/execution/README.md) |
| 电子发射与电离 | [Wehnelt 电子枪](../src/msdesign/components/transverse_helical_filament_wehnelt_electron_gun/README.md) · [电子轰击离子源 EI](../src/msdesign/components/apertured_tube_electron_impact_ion_source/README.md) |
| 传输、捕获与加速 | [RF 多极杆](../src/msdesign/components/rf_multipole/README.md) · [离子处理器 IP](../src/msdesign/components/ion_processor/README.md) · [正交加速器 OA](../src/msdesign/components/orthogonal_accelerator/README.md) |
| 反射与聚焦 | [单反射 TOF](../src/msdesign/components/single_reflection_tof/README.md) · [多反射 TOF（MR、棱镜与条带）](../src/msdesign/components/multi_reflection_tof/README.md) |
| 装配 | [OA → 单反射 TOF 的共轴传播、焦面和投影](../src/msdesign/assemblies/orthogonal_accelerator__single_reflection_tof/README.md) · [RF → IP → MR 的占据触发与重放](../src/msdesign/assemblies/rf_multipole__ion_processor__multi_reflection_tof/README.md) · [OA → MR 既有入口表的坐标与时钟](../src/msdesign/assemblies/orthogonal_accelerator__multi_reflection_tof/README.md) |
| 软件 | [SIMION 的 GEM、PA、IOB 和 Fly](../src/msdesign/adapters/simion/README.md) · [COMSOL 的 Java、MPH、求解与提取](../src/msdesign/adapters/comsol/README.md) · [CadQuery 的 STEP 导出与实体重开](../src/msdesign/adapters/cadquery/README.md) |
| 具体研究 | [MR 缩尺与历史回放](../research/compact_mr/README.md) · [COMSOL 对照](../research/comsol_particles/README.md) · 其余[研究入口](../research)按问题选取，固定工况和变量以具体调用为准 |
