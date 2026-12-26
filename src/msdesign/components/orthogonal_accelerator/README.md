# 正交加速器（OA）

设计开放式 OA 用 [OpenAccelerator](acceleration.py)。`plate_size_m` 定义推斥板和首栅框的外形，`aperture_size_m` 定义首栅框通孔、各理想栅和第一区选粒范围。两项可独立选形。两个数是局部 x、y 全边长，一个数是直径，单位均为米。下例从 14 × 10 mm 矩形板、直径 8 mm 圆孔改到直径 14 mm 圆板、8 × 6 mm 矩形孔。

```python
from dataclasses import replace
from msdesign.components.orthogonal_accelerator import OpenAccelerator

oa = OpenAccelerator(edges_m=(0., .005, .010, .020),
                     plate_size_m=(.014, .010), aperture_size_m=(.008,))
variant = replace(oa, plate_size_m=(.014,), aperture_size_m=(.008, .006))
```

矩形扫描轴以 `.x`、`.y` 结尾，圆形以 `.diameter` 结尾。换形后须重新选轴。所有长度为正，通孔须完全在板内且有余边。推斥板前表面和首栅框上游面取严格递增的 `edges_m` 前两项，板厚分别为 `repeller_thickness_m`、`ring_thickness_m`。首栅框下游面须早于第三个边界。后续边界仅有理想栅。改独立输入后由同一设计重新派生实体、观测面、通孔要求及栅，安装后的外部净空与网格分辨率需另查。

只算轴向运动或自定义实体用 `axial_accelerator(edges_m=...)`，以 N+1 个边界定义 N 区。矩形观测面用 `half_widths_m=(a, b)` 给两个半宽，圆面用 `radius_m=r` 给半径。未指定时观测面无限，不能用作理想栅。自定义结构的实体、边界、通孔和接线分别给定。历史屏蔽式案例由 [shielded_plates](geometry.py) 按原尺寸构造，保留侧向入口。

轴向边界依次为 `repeller`、从 1 起编号的 `intermediate_grid_i` 和 `exit_grid`。每段静态场为上游电势减下游电势再除以间距。实体和面使用同名组时电势须一致。独立轴向追踪显式传入各边界的驱动，完整实体投影还要覆盖所有实体电势组。

先固定实验时钟，保留粒子实际出生位置。出口选 `exit_grid` 正向有效事件。[static_exit](focusing.py) 以有序边界电势、出生位置、轴向初速、实验出生时刻、变量和阶数求理想出口响应。`extraction_envelope` 核对相关束团的能量极值和通过条件。[反求](inverse.py) 提供固定增能求推斥极、二区电压全解及任意区固定电势的尺寸设计。实测或模拟样本用 [sample_focus](../../analysis/optics/focus.py) 同时报零位置斜率和时间标准差最小的距离。要判断负值含义、局部聚焦或上游相关性，读[位置与速度聚焦](theory.md)。只调电压时先用解析对照判断加速方向。

`Accelerator.pulse(on_v, off_v, ...)` 指定所有开启电压、脉冲子集的关断电压和同一窗口。重复时给周期和次数。多脉冲到达若没有事件对应依据，不能按最近脉冲或统一按第一脉冲计算飞行时间。

`extraction_trigger` 只看闭时间窗内预飞快照，按安装位姿换回局部系。第一区轴向开区间、横向含孔径边缘。先取符合条件人数最多，再比较这批粒子的归一化三维均方根展宽、质心到区中心距离，依次取小，仍并列取早。横向按孔径半宽或半径、轴向按区长一半归一化。各级都按人数等权，区外粒子和探测器结果不参与。没有合格粒子返回空，缺测拒绝。

## 已知范围

[解析与统计例](../../../../tests/test_v0_science.py)覆盖 1、0.5、0.6 倍、正负离子及电子，以及重复穿面加权和离线保存。二区基准限真空静态轴向单调运动。理想栅面不含丝径、节距、边缘场或碰撞损失。联合聚焦需加入下游的速度与路径效应。
