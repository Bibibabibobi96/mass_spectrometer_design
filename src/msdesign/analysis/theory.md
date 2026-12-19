# 从观测到束流统计

只用内存中的出生、事件、终态或已对应的数值。面和孔径、有效方向、探测条件、控制时刻与合格线由专业调用者确定。研究说明比较对象、时间零点、窗口和随机条件。分析函数不读文件，不启动追踪，不按软件名、部件名或面名猜测物理意义。

## 分母与到达

从原始观测选择实例、面名、方向，按问题选择穿面序号。所有穿面统计要求窗口记录完整。已知缺测或只有终态时，不能把空事件表解释成零到达。完整记录仍需另查漏检和数值精度。

| 要回答的问题 | 调用和分母 |
|---|---|
| 有多少母粒子通过，发生多少次事件 | [`arrival_totals(source, selected)`](beam.py) 给出 `population`、`parents`、`events` 三组 `count` 和 `weight`。原出生按行与观测核对，计数保留零权重粒子 |
| 截止时通过的比例 | `transmission` 返回唯一通过者权重除以原母群权重，即 `parent_fraction`。正分母且无人通过才可报零。总权重为零时，明细中的比例为 `None`，要求单值则报错 |
| 此后会不会再通过 | `final_transmission` 只接受已通过或有明确 `TrackEnd.loss` 的正权重粒子。先通过后损失仍计入。别处停算、离域、接触、静止或到时限本身不能排除以后到达，未决时报出 ID 和原因 |
| 各种终态各有多少 | `terminal_counts(obs)` 遍历所有出生，按状态、原因、损失、边界种类、目标、身份依据和反射标记分组。可单独统计终态。统计吸收电极须有明确吸收和电极身份，未定位者单列 |
| 连续飞行中每一段通过多少 | `ordered_arrivals(source, obs, selections)` 从同一份观测依次选取，每项明确给 `plane`、`direction`、`crossing`。每阶段保留原母群、实际进入者和到达者。`cumulative_fraction` 以原母群为分母，`conditional_fraction` 以前一阶段到达者为分母。第一段从原出生算起。下游缺上游、时间倒置或重复选择同一事件均拒绝 |

例如原权重为 1、2、1，只有首粒子正向穿过指定面两次。`parent_fraction` 为 1/4，`event_yield` 为 2/4。事件产额可超过 1。碰撞、估计入射和有效穿面各用自己的事件定义。电离等独立事件由专业模型核对，再用原母群 `rows_for(..., coverage="events")` 得到行号，交给 [`event_totals(source, parent_rows=rows)`](population.py)。禁止直接用 ID 当行号。唯一子集用 `coverage="subset"`，用 `tally` 分别保留权重和人数，明确选 `weight_ratio_to` 或 `count_ratio_to`。

### 区域占据、产生与计量

- [occupancy](population.py) 取同刻快照及逐时刻、逐粒子的区域布尔表。每个时刻只统计实际存在且在区内的粒子。列可换序，缺测时人数和权重均未知。用 `peak_times_s((start, stop))` 返回闭区间内全部并列的正权重峰时刻。全零返回空，窗口中有缺测或无候选时刻则拒绝选峰。用 `ids_at(t)` 查成员，未记录或缺测时刻拒绝返回名单。穿面是流量样本，同刻占据受停留时间影响，不能互换。
- [product_totals](population.py) 接收原始出生、后代各群、完整产生事件和 `selected={产物群名: 实际入选ID}`。按直接事件逐代追溯，结果中的 `parents` 是有入选产物的原始粒子，`events` 在这里计入选产物。只适用于单母链、产物继承原权重。多反应物、统计重抽和改变代表数须另给计量依据。先由专业模型核对每次应有的产物，单靠已保存的关系无法发现根本没记下的产物。
- `transported_charge_c(source, particle_ids=...)` 对选定方向的唯一粒子按实际代表数求带符号电荷。相应的 `mean_current_a` 对 `count` 另给正的统计时长 `duration_s`，对 `rate` 直接使用每秒产生率。相对、重要性权重不能直接给绝对电流。净穿面电流还需分别按方向累计重复事件。

## 任务结果与接受图

[Outcomes](acceptance.py) 按一个明确任务把原始 ID 互斥且穷尽地分到 `passed_ids`、`failed_ids`、`pending_ids`、`missing_ids`。依次表示已满足、已排除、尚有机会和证据不足。`totals()` 给人数和权重。`bounds` 下限只计成功，上限再加未决与缺证据，原权重为零时无比例。这是当前证据允许的范围，抽样误差另算。

| 提问 | 使用方式 |
|---|---|
| 最终能否穿面 | [arrival_outcomes](beam.py) 取一个已选方向和序号范围。已知缺测或无确定结局的离域等保留证据不足。尚未穿面且因时限或别处主动停算的归入未决 |
| 停止时是否接触指定实体 | `contact_outcomes(obs, target=(实例, 实体))` 核对终止接触，未知实体单列。接触身份不说明几何位置精度、吸收或仪器有效命中 |
| 每段少了谁 | `ordered_arrivals` 的 `not_arrived_ids` 只列进入该段而未见下一站的 ID。查真实终态和上游观测后再研究机制 |
| 专业任务 | 由部件或装配直接给四组 ID。明确有效方向、返回分支、孔径、门窗和端点。通过一次、保持到截止、最终被检测分别评价 |

例如无场孔板后放置收集板。研究“本次停止时是否触及收集板”，用具名终止接触作为任务，触及孔板可排除该次成功。研究“最终会否穿过出口”，孔板接触若没有吸收等依据，仍可能缺少结论。分别报告。直线对照可用入口、出口两端最大半径核对圆柱孔，圆柱内部为凸集。掠边按事先声明的实体边界约定处理。

**接受度。** 先固定入口参考系、物种、条件、要求及覆盖。实际束流的比例用原权重。入口状态下的条件成功概率由指定的格内采样估计。面积或体积还依赖积分坐标和测度。更换入射分布、只改抽样密度或改变物理条件分别处理。

`acceptance_map(task, coordinates, particle_ids=..., edges=..., sample_weights=...)` 接收逐粒子的入口坐标、完整 ID、每个轴的分箱边界和该抽样方案下的权重。支持单变量或多维联合图。边界规则同直方图。只为实际采样的格分配行，`cells` 为格索引，`sample_cells` 按原出生行指向格，`counts` 与 `weight` 描述样本，`lower/upper` 给逐格界限。空格未测，零权重格不可估计。禁止连通彼此分离的通过区域或把最大已测通过点称为连续边界。

仅当格内分布对应所求测度且全覆盖时，`grid.integral(cell_measures=...)` 按 `cells` 行序给定各格测度，返回积分上下界。矩形笛卡尔格可用各轴宽度乘积，非均匀或变换坐标要按实际测度计算。输入束流偏向中心时，直接用该束的格内比例乘面积不一定代表均匀入射。随机碰撞需独立重复，单次命中无法划定确定边界。四极杆两横向平面可因入射 RF 相位相关，不能默认把两个投影通过率相乘。[四极质量过滤器的四维接受度](https://pubmed.ncbi.nlm.nih.gov/28657438/)

## 束斑、时间和能量分布

每行是一个样本。先确定要按粒子还是按事件计量。束流通常按粒子选一次到达，电离次数可以按事件累计。相同粒子的多次穿面不增加独立样本数。不可按事件顺序套用出生顺序的权重。

```python
from msdesign.analysis.beam import arrival_totals
from msdesign.analysis.population import moments

first = obs.select(plane=("tof", "detector"), direction=-1, crossing=1)
totals = arrival_totals(source, first)
if totals.parents.weight:
    weights = source.weight[first.parent_rows]
    spot = moments(first.position_m, weights=weights)
    delay = moments(first.time_s - trigger_s, weights=weights)
    print(totals, spot.sigma, delay.mean[0], delay.sigma[0])
```

`moments` 每列为一个量，返回样本人数与权重、均值向量、总体协方差矩阵和总体标准差。用 $\sum w$ 归一化，零权重不影响矩。`effective_count` 为 $(\sum w)^2/\sum w^2$，只描述权重集中程度。`weighted_quantiles` 对一维样本和指定的 `probabilities` 取累计权重首次达到该比例的观测值，等权也如此。两端取正权重的极值。空样本或全零权重没有分布。

上例束斑是实验系三轴的分量。需要探测面内分量时先投影到指定局部轴。`first.tof_s()` 是各粒子从出生算起的年龄，统一触发延迟按共同实验时刻相减。报告条件展宽时同时给原分母和通过比例，避免将孔径筛掉束尾误判为聚焦改善。接受度另需入射相空间、采样密度和通过条件。

## 相空间与发射度

[transverse](phase_space.py) 接收同一批局部位置 m、速度 m/s、`weights`、局部 z 传播方向 `direction=±1` 和本次允许计算斜率的速率下限 `min_axial_speed_m_s`。调用者用安装位姿分别转换位置和矢量。反向时仅反转纵向坐标 s，横轴保持原向。轴向速率不严格超过下限时先单独评价，禁止静默裁尾。

- `coordinates` 列为 x、dx/ds、y、dy/ds，斜率用横向速度除以有向纵速。`angles_rad` 用反正切。`statistics` 给四列的均值和完整协方差，`sigma` 绕自身中心，`rms` 绕所给原点。要看能量、时间和横向运动的相关性时，按同一组行追加对应量后调用 `moments`。
- `x` 和 `y` 各给一份几何 RMS 投影。发射度为位置与斜率的二阶中心矩阵行列式的平方根，不乘 4 或 π。用标准化加权样本的奇异值求面积，避免线性聚焦时两个近等的数相减。面积在数值精度内为零时不报 Twiss。其余按负协方差、位置方差、斜率方差分别除以发射度得到 α、β、γ。[SIMION 发射度定义](https://simion.com/info/emittance.html)
- 投影不等于完整耦合体积，也不能充当归一化或正则动量发射度。比较束斑与发散时同时报告传输和被滤掉的样本。RF 相位用 `circular_mean(phase_rad, weights=...)`，返回平均角与平均单位向量的长度。长度接近数值零时方向未定义。

## 比较两组工况

[`paired_arrivals(left, right)`](comparison.py) 用于同一出生母群、同一有效面和同一方向及穿面序号。两组可换行，按 ID 对齐后核对母群名、物种、权重、出生时刻、位置和速度。若同向有多次穿面，须先选定同一次。两组都要有完整记录，研究还须核实实验时钟、截止要求和采样条件可比。

1. `pairs.members` 也可直接用 `compare_members(source, left_ids=..., right_ids=...)` 比较同一母群内的两个已核实子集，例如两次占据峰。先报告 `population` 和左右各自的 `left`、`right`，再列 `only_left_ids`、`only_right_ids`、`neither_ids`。单边未到达不能直接判作物理损失。
2. `common_ids`、`weights` 和两侧的 `left_rows`、`right_rows` 按左侧出生顺序对应。`pairs.delta_time_s` 为右减左。其他量用 `pairs.members.difference(left, right)`，输入须分别按两侧选中行排列。只在共同样本上计算残差的加权偏移和展宽，另报逐粒子最大误差。没有共同样本时保留两边比例，不报残差为零。全员参考对照加 `.require_all()`，零权重也不能漏。
3. 改变出生状态或几何的受控实验，专业调用者先核对完整母群和声明的变换。多面多次事件可用 `event_sequence(obs)` 取得单次记录内按 ID、时刻和事件键排序的行号与键。核对键序列后再比较对应量。相同键不能证明两组物理条件相同。

[first_difference](comparison.py) 用同一次序的多个穿面，按 ID 对齐，分别给绝对时间、位置和速度分量公差。返回第一处有成员变化或超差的观测面、对应集合及各项超差 ID。没有发现时返回 `None`，不能证明两面之间或两边都未到达的运动相同。

对同一装配的不同离散，用 `flight_changes(left, right)` 对齐全母群、全部穿面、方向、次数和终态归属。过面时差按左侧事件行，停止时差及停止位置的三维距离按左侧出生行。时差为右减左。定时截止须同刻，接触则比较各自实际接触时刻的状态。缺少末状态、只有接触前采样、未记录穿面或终态分支不同均不能报全程差值。两软件对同一实体分别报告冻结和停止时，保留原判定，单独比较接触前共同穿面及具名碰撞证据。

## 扰动与候选评价

先确定同一物理量、母群、分母、时钟、事件和精度要求。不得从幸存粒子的展宽推断传输率。独立扰动、指定联动和扰动后重新调谐得到不同的响应。能用解析解时直接取导数并核对近似范围。有损失、换支路、峰切换或离散结构变化时，保留有限差异和成员变化。只有连续分支才做普通差分。

[central_slopes](sensitivity.py) 按输出行和输入列接收基准两侧 ±h 和 ±h/2 的四张对应矩阵，得到两档中心差分。各输入用相应 SI 步长。专业调用者先核对基准、对应 ID、分支及实际扰动。步长减半后的变化与求解精度、随机波动分开检查，不能自动认定导数准确。统计灵敏度用独立组内的配对差异。

[Assessment](selection.py) 一次只回答一个口径下的问题。几何不合法用 `invalid_design`，执行失败用 `failed`，缺测用 `incomplete`，科学依据不足用 `unverified`。均须给出原因。可靠测量用 `measured`。真实零通过按原母群记 0，此时峰宽无定义。目标按顺序给 `values`，硬条件按相同顺序给 `requirements`，未知项用 `None`。能否拟合由专业判据明确给 `fit`，未达标的测量也可用于拟合。

`select` 的 `directions` 逐项指定 `min` 或 `max`。单目标用 `single`，优先级按列序用 `priority`，加权用 `weighted` 并给非负权重与正尺度，互有取舍用 `pareto`。只在合格候选间比较。返回原行号，分别列出留选、拒绝、待定和可拟合。并列不擅自选第一个。

有可靠绝对误差界时逐项给 `errors`。强制下限和上限分别用 `meets_limit` 的 `min` 和 `max`，区间跨线保留未知。排名时仅在区间允许的所有情况下另一项都更好才淘汰。未给误差界时只比较报告值。差异无法分辨不能据此认定等效。不同工况的最小值、最大值、加权均值、总体标准差和达标权重比例用 `scenarios(values, weights=..., passed=...)`。极值覆盖全部工况，权重有实际概率依据时才解释为概率。

## 峰宽与分辨率

区分入射、有效命中、响应和信号。已有连续波形可直接使用。离散命中已由专业条件选定时，`pulse_train(time_s, hit_times_s=..., amplitudes=..., lag_s=..., response=...)` 对给定延迟上的响应做线性插值与叠加，支持范围外取零。各次命中幅度含义由探测模型确定。该计算不提供探测效率、死时间、饱和或感应电流的物理模型。

[峰形计算](peaks.py) 需要说明时间零点或质荷比标定、窗口、权重、背景和分箱依据。

- 有原始粒子样本时用 `histogram(values, weights=..., edges=...)`。边界须覆盖所给样本，区间左闭右开，最后一箱含右端点。`density` 为各箱权重除以箱宽，保留原权重尺度。截取窗口时另报剔除范围和权重。
- `half_height(axis, signal, background=...)` 接收已有曲线，也可用上面的 `centers` 和 `density`。以常数背景至唯一峰顶的中点为半高，左右分别线性内插，`fwhm` 为两交点之差。要求两侧都有低于半高的样本，拒绝平顶、半高平台、半高区分裂或峰内回折。检查分箱敏感性、噪声、肩峰和样本量，几何检查无法证明单峰模型成立。
- `gaussian_fwhm(sigma)` 只给高斯模型宽度 $2\sqrt{2\ln 2}\,\sigma$。样本极差、最大误差、标准差和三条参考轨迹的焦面斜率都不能直接报作实测半高全宽。
- `square_law_resolution(effective_time_s=T, time_fwhm_s=W)` 只给局部 $m/z\propto T^2$ 时窄峰的时间等效分辨率 $T/(2W)$，其中 $T=t_\mathrm{det}-t_0$ 用标定零点。其他标定按实际局部斜率换算。直接在质荷比轴测峰时用声明的质荷比除以该轴峰宽，单独标明口径。

`time_width_budget_s(effective_time_s=..., minimum_resolution=...)` 给出目标 $R_\min$ 对应的允许时间宽度为 $T/(2R_\min)$。基准已超出时先查模型。独立高斯展宽可按方差合成，相关项保留协方差，共同偏移另作标定误差处理。[旧仓时间误差预算](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/science/TOF_ERROR_BUDGET.md)

## 误差与独立样本

以下[计算](uncertainty.py)按证据选用。没有抽样依据时只报描述量和未知项。任何一个结果都不自动判定容差合格或因果关系。

| 需要回答的问题 | 对应调用与限制 |
|---|---|
| 哪几段相互抵消 | [segment_times](beam.py) 对同一次飞行的有序事件取完成全部选定段的粒子，`origin_s` 明确给共同起点或 `"birth"`。返回逐 ID、逐段时长，另用沿程统计保留损失。传给 `error_budget(values, weights=..., coefficients=...)`，每列一个系数。分段求和用全 1。各项方差和上三角交叉项之和为总方差，直接由配对和求总标准差。非线性误差传播使用局部系数时还须核对线性近似。[NIST 协方差传播](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty) |
| 比例的抽样波动 | `wilson_interval(successes=..., independent_trials=..., confidence=...)` 仅限等权独立且成功概率相同的二元试验。须先解决未决和缺测。[Wilson 区间](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm) |
| 独立重复差异 | `repeatability(independent_values, independent_ids=...)` 每次独立重复贡献一个值，给组间样本标准差和均值标准误。给出 `reference` 和 `reference_ids` 时按完整唯一组号配对后用当前值减对照值。独立复验用 `used_for_selection` 排除已参与选点的组号，重叠时拒绝统计。重开、复用和相同随机历程的重算只计一次。更改随机参数时先检查实际逐粒子历程，不能仅凭参数名、运行编号或相同总数决定独立性 |
| 同一来源的多次事件 | `cluster_mean_interval(values, weights=..., independent_ids=..., confidence=..., resamples=..., seed=...)` 把同祖先、同脉冲或同批的相关样本赋同一整数编号。按独立组等概率有放回重抽，用加权均值的百分位区间。组数少、组间不独立或未含零事件的组时不能据此推断原总体 |
| 数值细化变化 | `refinement(step_sizes, values)` 按步长从大到小给出相邻变化。仅在末三档等比细化、变化同号并缩小时估算观察阶。是否进入渐近范围须独立验证。随机波动、积分步长、记录间隔、候选时刻间隔和网格分别检查 |


## 分支与通道覆盖

往返、分束或可跳过的面逐一用 `passage` 指定实例面、方向与第几次。未记录该范围返回 `None`，其余按原母群给通过、确定未达、仍待观察和缺证据。只有确定所有下游成员均须按顺序经过上游时才用 `ordered_arrivals`。改变统计选择不改变运动。

沿已知通道按分支和截面分别统计有向穿越，保留原权重、边缘成员、回程和损失。通道未定时用 [swept_cells](footprint.py) 覆盖全部出生到实际终点的弦段，按稀疏格去重再合并相邻格。同刻速度跳变在作用点分开。每段必须光滑且有给定加速度上界，弦误差至多为该上界乘以时间间隔平方再除以八。未采到的碰撞或跳变不能用此界。显式增加束流与轮间漂移余量，软件边界留量另计。输出只给观测支持范围和原母群统计，不能据此推断未抽到的尾部、缩小分母或只保留成功轨迹。
