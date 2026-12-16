# 按任务找知识与实现

先选任务，再从下面取需要的入口，按顺序读一次。只取相关章节。知道要改什么、谁负责、可复用什么和如何判断结果后就可以停。遇到新影响再补读。每个专业入口就近给出代码、限制和必要专题。

| 任务 | 阅读顺序 | 何时扩展 |
|---|---|---|
| 保存、重读、扫参数 | [研究与计算](simulation.md) → 目标研究 | 物理条件变动查部件；准备重算先查复用 |
| 修改实现、增加能力 | 本页职责 → [开发原则](development.md) → 功能所有者 → 直接消费者 | 改了公共语义才扩大验证范围 |
| 判断结论、收敛或误差 | [科学验证](validation.md) → 对应部件或装配的证据 | 有分歧查首次出错的物理或技术环节 |
| 从已有结果继续 | 目标工作点 → 计算 → 存储 | 需要实际启动才读相应技术和执行条件 |
| 组装仪器 | 涉及的部件接口 → 目标装配 | 改位姿看几何，改相位看驱动，跨段看身份与时钟 |
| 排查软件故障 | 相应适配器 → 命中的专题 | 触及原件、资源或试次再看存储或执行 |

## 公共能力

| 需要的知识 | 入口与职责 |
|---|---|
| 带电粒子、出生和分母 | [物种与物理](../src/msdesign/physics/README.md)定义质量、电荷、能量；[母群](../src/msdesign/particles/README.md)保留 ID、权重与出生 |
| 形体、驱动与传播 | [几何](../src/msdesign/geometry/README.md)管位姿、电极与面；[场](../src/msdesign/fields/theory.md)管电势响应和波形；[追踪](../src/msdesign/tracing/README.md)管传播、事件与终态 |
| 从数据得到指标 | [分析](../src/msdesign/analysis/theory.md)只读内存数据，给出通用计量方法 |
| 继续哪一步 | [计算](../src/msdesign/compute/README.md)组织具名计算和恢复，调用部件判据 |
| 能否重用、是否实际启动 | [存储](../src/msdesign/store/README.md)给出资产、试次及观测身份；[执行](../src/msdesign/execution/README.md)管资源、进程和运行事实 |

## 部件

- [RF 多极杆](../src/msdesign/components/rf_multipole/README.md) · [离子处理器 IP](../src/msdesign/components/ion_processor/README.md) · [正交加速器 OA](../src/msdesign/components/orthogonal_accelerator/README.md)
- [单反射 TOF](../src/msdesign/components/single_reflection_tof/README.md) · [多反射 TOF（MR、棱镜与条带）](../src/msdesign/components/multi_reflection_tof/README.md)
- [Wehnelt 电子枪](../src/msdesign/components/transverse_helical_filament_wehnelt_electron_gun/README.md) · [电子轰击离子源 EI](../src/msdesign/components/apertured_tube_electron_impact_ion_source/README.md)

## 装配

| 要检查的关系 | 入口 |
|---|---|
| 共轴传播、联合焦面和投影 | [OA → 单反射 TOF](../src/msdesign/assemblies/orthogonal_accelerator__single_reflection_tof/README.md) |
| 入口位置、速度和真实出生时钟 | [OA → MR](../src/msdesign/assemblies/orthogonal_accelerator__multi_reflection_tof/README.md) |
| 占据触发、接口顺序与共同前缀 | [RF → IP → MR](../src/msdesign/assemblies/rf_multipole__ion_processor__multi_reflection_tof/README.md) |

## 技术与研究

- [SIMION](../src/msdesign/adapters/simion/README.md) 处理 GEM、PA、IOB 和 Fly。[COMSOL](../src/msdesign/adapters/comsol/README.md) 处理 Java、MPH、求解和提取。[CadQuery](../src/msdesign/adapters/cadquery/README.md) 处理 STEP 导出与实体重开。
- [MR 缩尺与历史回放](../research/compact_mr/README.md)和 [COMSOL 对照](../research/comsol_particles/README.md)各有独立复现步骤。其余[研究入口](../research)按要回答的问题组织，固定工况和变量以具体调用为准。

## 依赖方向

下图给出职责方向。实线表示谁使用谁的能力，虚线表示运行时选定的技术。直接函数可以独立调用，无需穿过每一层。

```mermaid
flowchart TD
    R[研究] --> A[装配]
    R --> P[部件]
    R --> C[计算]
    R --> T[适配器]
    A --> P
    A --> F[公共科学模块]
    C --> P
    C --> F
    C --> E[执行]
    C --> S[存储]
    C -.-> T
    E --> S
    T --> F
    T --> S
    P --> F
    S --> F
```

1. **研究选择条件。** 实验用具名参数选择部件、技术和对照。包内不导入研究、测试或旧仓。重复调用同一计算可形成迭代，源码依赖仍然单向。
2. **部件决定科学条件。** 同一部件可有多种结构和多个独立实例。部件之间不互相导入。实例位置、时序配合和耦合条件归装配。多部件通用算法放回对应公共模块。
3. **计算组织调用。** 例如调 P2，部件给建议，计算恢复候选，执行安排启动，存储提供已有事实，适配器翻译电极和回调。存储不能为了解读工作点反向调用协调器。
4. **定位具体实现。** 从专业页直接进入具名模块。包入口只说明或导出公共接口。适配器从存储模块取得文件身份，运行对象由调用方传入。当前有些研究入口仍负责 GEM 构造、区域输入或身份计算，修改前沿实际调用确认其作用范围。

## 新知识放在哪里

把能改变下一次判断的知识留在做判断的地方。通用关系归公共模块，特定结构的理论、适用范围和验证数字归部件，组合后新出现的条件归装配。软件故障和格式限制归适配器，单次工况归研究。只需参数含义时直接查签名及 docstring。当前结果与正文冲突时核查实现和原始证据，不能仅凭目录、历史通过或模型存在提升结论。
