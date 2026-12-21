# 双压力区离子处理器（IP）

## 两区矩形结构

[Rectilinear](geometry.py) 的局部 +x 是导入方向，+y 是引出方向。直接取 `two_pressure_design().electrodes` 得到具名导体。导引、HP、LP 的分界由长度推导，`split_m` 是两压力区的分界位置，`extraction_x_m` 是 LP 中点。安装后统一变换几何、气体和观测条件，保持通道键的实例前缀。气体区域独立于金属，轴向压力近似须另行指定。`outer_span_m` 分别给出中心向入口和末端的覆盖，`outer_radii_m` 是中央和两端的内表面距离。主引出缝与屏蔽缝各给全长和全宽，不能联动。每个实例先检查净空与实际形体，再求同一装配的场。

具名设计用 30/100/80 mm、2 mm 内切半径与 8×0.8 mm 狭缝。结构和时序依据[双压力区研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC10767742/)及[历史工况](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/ion_processor/config/baseline.json)。导入杆数、入口孔径解释、板厚、屏蔽和间隙均作为研究假设。HP 角片采用连续斜面，LP 外片连续折弯，辅助片厚度明确给定。该模型与旧阶梯离散及未公开机械图均须区分。

## 工作条件

[extraction_wiring(instance)](electrodes.py) 给出 E01–E15 的连接，四路同频独立载波共用相位基准，HP 相对 LP 的固定差由工况 `hp_phase_rad` 给出，零为同相。十五个输入与十五组电极数目相同，含义各异，不能据此推断电源台数或空间响应数。`Extraction.resolve(instance, quench_s=...)` 给出完整驱动表和实际引出时刻。无淬灭对照的引出时刻为 `None`。以秒给出绝对时刻，以单极峰值构造 RF，历史微秒、峰峰值和向量顺序只在[原数据入口](../../../../research/ip_extraction/run.py)换算。[捕获与引出判据](capture.py)按原始 ID 统计。改变气浴、势阱、门控或抽样前读[时序与捕获](theory.md)。

## 双压力气浴

[dual_pressure](gas.py) 接收高、低压区各自的局部气体组分、范围与安装位姿。局部 +x 从导入段指向引出端。点查询在导入终点归高压区，在高压终点归低压区。两段均要求 |y|、|z| 严格小于给定半宽。查询盒内其余位置按该工况取真空，盒外不作推断。沿轨迹按实际进入方向换区。装配给出盒外介质和实例优先级。

按下列旧假设，静止 524 u 离子在两区的热碰撞率分别约 2.6103×10⁵ 和 5.2206×10⁴ s⁻¹。只用于校核相对速度和压强换算，不能据此认定捕获或引出。预飞与重放需固定气体、模型和事件随机条件，比较淬灭实际生效前的共同历程。

**淬灭时刻待验。** 圆杆对照用同一批 48 个 524 u 离子，每 0.1 µs 统计一次 5 < z < 6.5 mm 内的离子。保留每组全部并列峰和成员，按已定规则取最早峰重放。SIMION 四组随机样本在 4、2、1、0.5 ns 上限下，平均占据的峰依次在 1.3 与 1.8 并列、1.3、1.8、1.3 µs。COMSOL 固定 4 ns 场采样，4 和 1 ns 追踪的三组平均峰都在 1.8 µs，但逐组最早峰成员交集只有 18、22、25 个。均值的峰与一次预飞选点分开报告。独立改变候选间隔、记录时刻、积分步长和随机样本，重放先核共同前缀，再验引出。复核历史效率还需目标体系截面、全电极与有限气区，并按下述六项判据重验。

## 热圆柱束团

[thermal_cloud](source.py) 按局部 x 轴构造同刻的圆柱束团。六列分位依次用于横截面积、方位、轴向位置、正向截断高斯动能和两个独立横向热速度。正式抽样不插入中心粒子。只在[原研究复现](../../../../research/ip_extraction/run.py)中按原分母保留指定首行，其余用从 1 开始的无扰乱 Halton 序号。独立诊断组不参与占据和效率判定。

## 如何评价

`occupancy_trigger(snapshots, window_s=闭区间, capture_mask=区域布尔表)` 接收[同刻快照](../../tracing/README.md)，区域判定按快照的时刻和粒子列排列。按 ID 对齐原权重，等权用计数，不等权用 `fsum` 减少换序造成的舍入误差。返回触发时刻和区域统计 `region`。读取 `region.counts`、`region.weights` 及 `region.ids_at(t)`。先取窗内正权重的最早最高峰，空区无触发，缺测拒绝选择。

`outcomes` 保留原母群 `population`、捕获 `captured`、引出 `extracted` 和交集 `both` 的人数与权重。`capture_fraction`、`extraction_fraction` 和六项判定中的两项效率使用原母群总权重。`conditional_extraction_fraction` 用交集权重除以捕获权重。分母为零时保留未知。按人数核对旧报告用 `count_ratio_to`。高压区捕获用局部轴坐标闭区间。`functional_checks` 的低压占据要求引出前样本处于开区间内，还需单独核对捕获率、引出率、高压区平均动能、轴向展宽和引出平均能量。缺坐标不能从能量倒推占据。

## 历史证据

- **IP**　重建 524 u、100 粒子母群。3.7 MHz，单电极 1000 V 峰峰值，两组反相。规定氮气浴 1 和 0.2 Pa、300 K、28 u。[旧工况的截面](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/physics/data/hs1_example_assumption.json) 2.27×10⁻¹⁸ m² 沿用 [HS1 氦气与约 200 u 离子示例](https://simion.com/info/collision_model_hs1.html)，用于 524 u 离子与氮气时仍待标定。旧摘要捕获和引出各 97/100，条件引出 97/97，停止 ID 24、64、80。高压区平均动能 0.04277 eV，轴向标准差 0.3263 mm，平均引出能量 3892.11 eV，到达时间标准差 3.179 ns。97/100 只属于固定摘要。缺少引出前逐粒子局部坐标，无法确认低压区占据，六项整体资格待验。未找到该次原始事件与终态，定速抽样不能证明热气浴 HS1 轨迹。

[离线检验](../../../../tests/test_ip_science.py)区分统计口径、时钟、随机流和全程追踪。
