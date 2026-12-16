# Fly 的时钟、碰撞和记录

## 出生与 RF

`flight_command` 需要可读的一实例 IOB 和普通载体 PA。FLY2 位置从 m 转 mm，速度从 m/s 转 mm/µs，质量转 u，电荷转元电荷倍数。当前写入 `tob=0`，真实出生时刻在配置中按槽位提供。[flight.lua](flight.lua) 以出生微秒加原生飞行微秒计算 RF 相位。不可再加一次出生偏移。槽位的单位权重也不能替代源权重。

旧仓曾在初始化回调中局部声明 RF 对象，后续调压回调看不到它。重启与连续两条路径均得到 52/5000，仍然全部失去真实 RF 传输的证明力。先核电极实际电压在零点与波峰的值，再看瞬时场与轨迹。重叠 PA 还需确认实际选中的实例。[失效对照](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/history/integrations/20260911__single-flight-documentation-and-invalidated-comparisons.md#L338)

## 结果异常时

留存步点恰好落在面上时核对前后符号。`read_flight` 排除出生在面和同侧切触；对明确以时限停止、末步恰在面上的情形，另以倒数第二点和法向速度判断。这条规则不能推广到缺失末态的记录。

1. 核对 `fly_started`、`fly_completed`、进程日志和轨迹表。区分启动过、执行完、记录完整。截断的已飞试次仍占消耗。
2. `read_trajectories` 读出逐粒子轨迹。确认母群、初态、实际时间间隔和每个终态。不能从轨迹质量设置推断实际步长。
3. `read_flight` 按原始步提取有向面，核对穿越前后两侧、有效孔径和速度。记录尾端缺少另一侧时不能凭外推判为夹住平面的事件。
4. 保留程序性停止与原生碰撞的不同来源。旧仓一个受控例在 5 µs 回调内观察到过面，终止记录仍是 4.5 µs。此时回到原始步和终态逐个核对，不能用回调覆盖最后记录。[停止回调反例](https://github.com/Bibibabibobi96/mass_spectrometry/commit/c87ec201f)

比较两档步长时逐 ID 报告事件是否改变，再比较相同分支的时间和位置。参考积分加密与原生步长加密分别给出证据。

旧仓曾把独立粒子拆为不重叠的 ID 区间，复用同一工作台。只有相互作用、共享反馈和跨粒子控制均不影响轨迹时才能这样比较。每个进程仍要加载阵列，合并时须核对完整母群和每个终态。此[历史经验](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/docs/tools/SIMION_REFERENCE.md#L49)不改变本仓原生串行授权。
