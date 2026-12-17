# 对照原尺寸与 0.6 倍 MR

研究问题是同电势、同初速的几何相似能否延伸到对应事件序列。原版与缩尺版使用一致的母群、能量、场代次和观测定义。位置相对实验原点缩放，保持真实出生时刻。另设随长度同比缩短的积分步长，分开判断物理缩尺和离散误差。

## 先做离线比较

对两份已保存的 MR 观测目录，可在仓根导入 `from research.compact_mr.compare import compare`，调用 `compare(original_dir, compact_dir, scale=0.6)`。[compare.py](compare.py) 按实例、面名、ID、方向和穿越次序配对，比较 TOF 比、归一化位置和速度偏差，分母为各粒子原版飞行年龄。`seam_planes(scale)` 给出冻结 0876 邻区交界面。用同一试次和母群取得这些面的完整双向观测，再调 `seam_errors(base, obs, scale)`。只对 x = 0 切面的实际穿缝位置比较相邻区域的电势和轴向场，不给全域保证。

棱镜、条带和探测器的测量输入包含提取方法。方法改变后，旧测量仍可查阅，不能直接当作新方法的结果。探测器重测复用同一试次、母群、提取方法与面的完整观测，按[探测器判据](../../src/msdesign/components/multi_reflection_tof/theory/detector.md)核对接触。已有配套观测就不重读原始轨迹。换面时从已接受步补提取，不增加飞行。

**判断相似性前**，`compare` 拒绝已知缺测或记录不完整的输入，按实例和面名核对轴向、缩放后的位置、中心、孔径及事件选择范围。面表可换序，面定义按给定比例精确比较。母群名和物种须相同，ID 须完整对应。`compare` 按 ID 同步对齐出生、停止原因与损失依据，不得单独排序 ID 或改写原表。零误差只说明对应记录的数值相符，场是否相似、事件有无漏检和精度是否足够仍须另有依据。

## 需要推进时

**构造候选时**，用 `dataclasses.replace` 从不可变的观测面产生新条件。`problem` 仍直接持有传入的 `tuning`，改变优化设置时另建值，避免影响其他候选。

[study](run.py) 可能触发原生动作。已授权批次的 `run` 和仓外输入 `base` 备齐后，`point = study(run, base, .6, stop_after="drift_period")`，后续传 `resume=point.ref`。`pitch_m` 是未缩放的六组三轴格距，须与 `field_versions` 的 PA 头相符。自定义时同时传 `detector_plane`（实例 `mr_entry` 的矩形 `ObservationPlane`）及 `detector_offset_m`（沿负法向到撞击面的正距离），用未缩放米值。两者省略时读原探测面。出生轴始终取自原 OA 安装位姿。离线重测需保留这份位姿证据。另传 `prism_voltages_v`、`step_s` 和 `duration_s`。改 P2 后没有配套条带场就停在已有结果。

**改格距不等于网格加密。** 当前 `problem` 沿用冻结的六区原点、点数和有效框，`pitch_m` 只替换间距。设置减半不能保持原覆盖；按固定覆盖新建不同点数的 PA 也不能直接通过这条冻结路径。该能力待验，不能将结果当作同域收敛对照。变更电压也需核对引用了哪一版边界与条带场。

**区分调压策略与实际飞行。** 目前 P2 的 `field_id` 由整组阶段输入生成，包含优化设置。离线固定候选和物理条件，只改 `max_flights`，该值改变而同一候选的飞行请求键不变。不能仅凭它判定场已更换或需要复飞。复用时核对实际场、母群、驱动、追踪条件及已发布试次。优化上限不能改变批次授权或抹去已发生的消耗。

## 只复原历史棱镜建议

在仓根运行，准备原资产和与其一致的只读目录快照。该脚本检查历史回调，不发起 Fly。

```text
python research/mr_prism_voltage_search/run.py --old-store OLD_ASSET_STORE --catalog-snapshot READONLY_SNAPSHOT.sqlite
```

按试次顺序区分已启动、截断、可拟合点和达标工作点。发现首处偏差时先核对对应场身份、物理电极映射和回调覆盖，不改写历史。
