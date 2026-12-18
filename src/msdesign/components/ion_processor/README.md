# 双压力区离子处理器（IP）

[electrode_drives](electrodes.py) 接收实例名、基准、工况和淬灭时刻，返回 E01–E15 的具名驱动表和引出时刻。无淬灭对照的引出时刻为 `None`。只有与历史向量核对时才按 E01–E15 排列。[捕获与引出判据](capture.py)按原始 ID 统计。输入 RF 峰峰值指单电极，时基取实验时钟，淬灭时刻由研究给出。改变气浴、门控或抽样前读[时序与捕获](theory.md)。

## 热圆柱束团

[thermal_cloud](source.py) 按局部 x 轴构造同刻的圆柱束团。六列分位依次用于横截面积、方位、轴向位置、正向截断高斯动能和两个独立横向热速度。正式抽样不插入中心粒子。只在[原研究复现](../../../../research/ip_extraction/run.py)中按原分母保留指定首行，其余用从 1 开始的无扰乱 Halton 序号。独立诊断组不参与占据和效率判定。

## 如何评价

`occupancy_trigger(snapshots, window_s=闭区间, capture_mask=区域布尔表)` 接收[同刻快照](../../tracing/README.md)，区域判定按快照的时刻和粒子列排列。按 ID 对齐原权重，等权用计数，不等权用 `fsum` 减少换序造成的舍入误差。返回触发时刻、逐时刻人数与占据权重。

`outcomes` 保留原母群 `population`、捕获 `captured`、引出 `extracted` 和交集 `both` 的人数与权重。`capture_fraction`、`extraction_fraction` 和六项判定中的两项效率使用原母群总权重。`conditional_extraction_fraction` 用交集权重除以捕获权重。分母为零时保留未知。按人数核对旧报告用 `count_ratio_to`。高压区捕获用局部轴坐标闭区间。`functional_checks` 的低压占据要求引出前样本处于开区间内，还需单独核对捕获率、引出率、高压区平均动能、轴向展宽和引出平均能量。缺坐标不能从能量倒推占据。

## 历史证据

- **IP**　重建 524 u、100 粒子母群。3.7 MHz，单电极 1000 V 峰峰值，两组反相。规定氮气浴 1 和 0.2 Pa、300 K、28 u。[旧工况的截面](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/physics/data/hs1_example_assumption.json) 2.27×10⁻¹⁸ m² 沿用 [HS1 氦气与约 200 u 离子示例](https://simion.com/info/collision_model_hs1.html)，用于 524 u 离子与氮气时仍待标定。旧摘要捕获和引出各 97/100，条件引出 97/97，停止 ID 24、64、80。高压区平均动能 0.04277 eV，轴向标准差 0.3263 mm，平均引出能量 3892.11 eV，到达时间标准差 3.179 ns。97/100 只属于固定摘要。缺少引出前逐粒子局部坐标，无法确认低压区占据，六项整体资格待验。未找到该次原始事件与终态，定速抽样不能证明热气浴 HS1 轨迹。

[离线检验](../../../../tests/test_ip_science.py)区分统计口径、时钟、随机流和全程追踪。
