# 执行事实、额度与中断

[Run](__init__.py) 绑定一个外部批次根。实例化会初始化索引，纯只读调查直接使用一致的只读快照。软件允许调用不等于已获本批授权。开始前先按根规则核对授权、旧研究占用及实际启动证据。读取商业模型也可能启动外部进程。

## 先看试次，再决定动作

| SQLite 状态 | 如何处理 |
|---|---|
| `published` | 取相同请求与上游的已发布原件 |
| `finished` | 已完成，检查并补发布，避免重做计算 |
| `reserved`、`running`、`unknown` | 查实际进程、启动标记、日志和结果，存疑继续占额 |
| `not_started` | 保留未启动证据，查空间、输入及候选占用 |
| `failed` | 保留原试次，查明是否已启动和消耗，禁止自动重试 |

[预留逻辑](../store/index.py) 在同一事务内查询命中、在途和限额，实际进程在事务外运行。`fresh=True` 表示请求独立试次，不能用来跳过核账。对照 `attempts` 中的类型、上下游、命令、退出和 charge。明确区分编译、基础准备、读取、求解及飞行。进程退出码为零仍需对应动作的完成信号和输出校验。证据冲突时不手改索引。

## 空间与耗时

`msdesign.execution.space_preview({path: peak_bytes}, reserved=reserved, keep_free=minimum)` 按卷合并路径到字节数的映射。所需可用量为新增峰值、未落盘预留及最低留空之和。同一卷的不同路径共享空间；按实际重叠时段估计工作副本、输出和发布增量。

分别量调用总时长、准备、外部进程、提取和发布，比较相同输入的首次、复用和独立运行。旧 MR 一组九次 Fly 共 319.275 s，调用共 1711.854 s。差额含多类开销，不能直接归因于哈希或外部程序。先查重复准备、复制和启动，避免为计时再扫描大文件。[旧试次口径](https://github.com/Bibibabibobi96/mass_spectrometry/blob/3fe1abfe092779866507f704cfcc9dc56f2b899b/src/msplatform/components/multi_reflection_tof/docs/PROJECT.md#L56)
