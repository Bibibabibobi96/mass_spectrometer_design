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

## 比较两组工况

[`paired_arrivals(left, right)`](comparison.py) 用于同一出生母群、同一有效面和同一方向及穿面序号。两组可换行，按 ID 对齐后核对母群名、物种、权重、出生时刻、位置和速度。若同向有多次穿面，须先选定同一次。两组都要有完整记录，研究还须核实实验时钟、截止要求和采样条件可比。

1. 先报告 `population` 和左右各自的 `left`、`right`，再列 `only_left_ids`、`only_right_ids`、`neither_ids`。单边未到达不能直接判作物理损失。
2. `common_ids`、`weights` 和两侧的 `left_rows`、`right_rows` 按左侧出生顺序对应。`delta_time_s` 为右减左。只在共同样本上计算残差的加权偏移和展宽，另报逐粒子最大误差。没有共同样本时保留两边比例，不报残差为零。全员参考对照加 `.require_all()`，零权重也不能漏。
3. 改变出生状态或几何的受控实验，专业调用者先核对完整母群和声明的变换。多面多次事件可用 `event_sequence(obs)` 取得单次记录内按 ID、时刻和事件键排序的行号与键。核对键序列后再比较对应量。相同键不能证明两组物理条件相同。

## 峰宽与分辨率

[峰形计算](peaks.py) 需要说明时间零点或质荷比标定、窗口、权重、背景和分箱依据。

- 有原始粒子样本时用 `histogram(values, weights=..., edges=...)`。边界须覆盖所给样本，区间左闭右开，最后一箱含右端点。`density` 为各箱权重除以箱宽，保留原权重尺度。截取窗口时另报剔除范围和权重。
- `half_height(axis, signal, background=...)` 接收已有曲线，也可用上面的 `centers` 和 `density`。以常数背景至唯一峰顶的中点为半高，左右分别线性内插，`fwhm` 为两交点之差。要求两侧都有低于半高的样本，拒绝平顶、半高平台、半高区分裂或峰内回折。检查分箱敏感性、噪声、肩峰和样本量，几何检查无法证明单峰模型成立。
- `gaussian_fwhm(sigma)` 只给高斯模型宽度 $2\sqrt{2\ln 2}\,\sigma$。样本极差、最大误差、标准差和三条参考轨迹的焦面斜率都不能直接报作实测半高全宽。
- `square_law_resolution(effective_time_s=T, time_fwhm_s=W)` 只给局部 $m/z\propto T^2$ 时窄峰的时间等效分辨率 $T/(2W)$，其中 $T=t_\mathrm{det}-t_0$ 用标定零点。其他标定按实际局部斜率换算。直接在质荷比轴测峰时用声明的质荷比除以该轴峰宽，单独标明口径。

目标 $R_\min$ 对应的允许时间宽度为 $T/(2R_\min)$。基准已超出时先查模型。独立高斯展宽可按方差合成，相关项保留协方差，共同偏移另作标定误差处理。[旧仓时间误差预算](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/science/TOF_ERROR_BUDGET.md)
