# RF → IP → MR 的预飞和重放

[联合研究](../../../../research/rf_ip_mr/run.py)的 `automatic` 选择接口和统计口径，调用 [capture_replay](../../compute/README.md#预飞和控制重放) 组织两次追踪。正式路径从相同出生重放，只在选定时刻改变控制。

`automatic` 显式给共同运动依据 `basis`、目标安装名 `instance` 和位姿 `placement`。两次追踪交付的 `ReplayPass.source` 须与原母群逐行一致。调用前指定共同实验时刻 `candidate_times_s`。预飞快照统一为实验坐标，只在判定捕获范围时逆变换一次。粒子列可换序，不能漏掉尚未出生的粒子。选时按 [IP 预飞判据](../../components/ion_processor/theory.md)，窗内缺测时不启动重放。

## 核对触发前的运动与过面顺序

[检查接口](handoff.py)前先用几何模块的 `check_connection` 确认两个实验系接口的中心位移和有向法向。用 `IP_COMPATIBLE_FRAME.local_position` 把实验坐标换回 IP 局部系。各段频率可不同，但波形使用相同实验时间。共同采样与公差按[运动比较规则](../../tracing/README.md)核对，另查随机条件是否对应。

`automatic` 按 `selections` 中每个接口的 `plane` 、`direction` 和 `crossing` 选择有向过面序号，交给[沿程统计](../../analysis/theory.md#分母与到达)核对同一次正式飞行的上游身份和事件顺序。`interfaces` 逐段给出原母群、进入者、到达者的计数和权重、全程和本段的加权比例及该段首次未见到达的 `not_arrived_ids`。`selected_ids` 只描述预飞触发时的在区成员。禁止把不同飞行的局部结果拼起来。计数与占据权重含义不同。未选择接口或无触发时返回 `None`，已要求接口但记录缺测时报错。边界重新释放只检验给定入口的下游，不能代表上游和下游场耦合。

## 证据范围

- **联合离线示例**在 1、2、3 µs 分别得到占据权重 1、3、3。看完 3 µs 后回顾选出 2 µs，预飞和重放使用同一份预设的触发前记录。该例检验选择逻辑和坐标变换，真实接口、场覆盖与连续传输待验。
- **旧分段结果**中 100 u 未捕获，524 u 引出 81/100。该比例只适用于当时的分段工况。
