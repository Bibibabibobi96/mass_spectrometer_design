# 一次计算中谁负责什么

[入口](../README.md) · [重读与复用](usage.md) · [验证范围](validation.md)

## 为什么保存出生和事件两份数据

一个母粒子可能未到达，也可能多次穿面。只保存命中者会丢掉分母。母群保持原 ID、权重和出生时刻，事件用 ID 指回原母群。相邻部件共用实验时钟。有效穿面描述观测，撞击描述物理终止，积分停止描述数值行为。没有证据时保留未知。

## 修改应该落在哪里

| 要改变什么 | 唯一负责处 |
|---|---|
| 物种、电荷、单位、出生与权重 | `physics.py` 和 `particles.py` |
| 形体、刚体位姿，场和波形，追踪与事件，统计量 | `geometry/`、`fields/`、`tracing/`、`analysis/` 各管自己的量。速度只旋转。分析只读内存数据 |
| 镜面、P1/P2 建议和科学接受条件 | `components/multi_reflection_tof/`。不同部件互不导入 |
| OA 与 MR 位姿及入口时间 | `assemblies/`。单独部件不依赖装配 |
| 先做哪步、从哪一步恢复 | `compute/`。计算函数显式接收所选技术，不内置厂商选择 |
| 原生文件、命令、原始格式 | `adapters/`。执行事实由 `execution.py` 和 `store/` 管理 |
| 本轮想回答的问题、工况和对照 | 仓根 `research/`。包内代码不得依赖研究脚本或旧包 |

包内路径相对 [src/msdesign](../src/msdesign)。下图表示主要职责的调用方向，技术由研究者传入。它不枚举所有直接导入。

```mermaid
flowchart TD
    R["研究实例"] --> C["具名计算"]
    R --> A["装配"]
    A --> P["部件判断"]
    C --> P
    C --> F["通用飞行"]
    F --> T["传入的技术"]
    F --> E["执行与读写"]
    T --> V["厂商文件与命令"]
    P --> D["公共物理与观测"]
    E --> D
```

## 三种身份不能混用

改变几何或物理条件，先判断是否仍在解同一个问题。相同问题可对应不同版本的场与轨迹。相同资产也可对应多次独立尝试。试次记录回答实际启动了几次，不能通过更换分析窗口或资产改写。

直接函数的签名和单位看源码及 docstring。研究设置的输入与结果范围见 [验证范围](validation.md)。

## 同一几何如何进入不同计算

[电极](../src/msdesign/geometry/electrodes.py)描述局部实体、开孔与电势组。[OA 与单反射 TOF 装配](../src/msdesign/assemblies/orthogonal_accelerator__single_reflection_tof.py)决定实例位姿。STEP 使用毫米，SIMION 按选定格距离散，COMSOL 依模型长度单位建域。三种投影分别核对，理想透明网面不能当作金属实体。当前解析追踪只支持相容的共轴场段，横向自由漂移，在脉冲跳变处拆步。完整装配从原始出生追踪，过缝时保持 ID、权重与时钟。

[IP](../src/msdesign/components/ion_processor.py)决定电极时序和捕获统计。[联合装配](../src/msdesign/assemblies/rf_multipole__ion_processor__multi_reflection_tof.py)组织预飞与重放。电子枪和 EI 各自定义释放和计量，CAD 适配器只投影实体并做形状核对。电子枪收集权重与 EI 发生过电离的母电子权重是不同物理量。
