# 用 OA 出口记录核对 MR 入口

现有转换用于检查旧分段结果的坐标、粒子配对和时钟，也可为独立 MR 研究提供给定初态。整机连续模拟直接从原出生追踪，途中不从入口表重新发射。

[注入实现](injection.py) 的 `injection_from_oa(source, obs, placement)` 接收原出生母群、已经选择的 OA 有效面和方向，以及从当前坐标到 MR 入口系的刚体变换。不要仅凭两个面同名就接续。

1. 核对面中心、传播方向和孔径。只接受未按序号筛选或明确选择 `crossing=1` 的观测。函数取每个 ID 的首次有效穿面，按原母群顺序建立 `entrance`。
2. 位置做旋转和平移，速度只旋转。入口出生列记录实际过面时刻。检查速度大小、角度和 MR 电势基准，不能在接口无依据地重置能量或 RF 相位。
3. `MRLaunch.source` 仍保存真实出生。`launch.tof_s(mr_observation)` 先核对 MR 观测绑定的 `entrance`，按 ID 减原出生时刻。`mr_observation.tof_s()` 仅给出从 MR 入口起算的时间。对未到入口者保留全程分母。

[历史装配几何](geometry.py) 只解释已给出的记录。`oa_placement` 核对起止坐标系，恢复 OA 出口原点到 MR 的位姿。`observation_planes` 保留 MR 协议中的完整中心、法向和可选半径。`detector_geometry` 另核对实例、矩形两轴及入射面到撞击面的正间距。长度只在导入时由 mm 转 m。

入口表没有描述接口外的运动，尤其不能据此推断持续碰撞的影响。[变换和配对样例](../../../../../tests/test_oa_mr_handoff.py)
