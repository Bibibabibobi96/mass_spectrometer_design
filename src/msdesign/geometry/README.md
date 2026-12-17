# 几何、位姿和观测面

## 从局部设计到装配

部件给局部尺寸、实体、电势组和观测面。装配给 [Instance 与 Layout](layout.py) 确定安装名称和位姿。只算局部几何就直接用部件。只用面时取 `layout.planes`，不会为此构造实体或调用软件。查询一个实验坐标点落在哪些实体内部用 `layout.containing(point_m)`，重叠时保留全部命中。

| 要辨认的对象 | 唯一依据 | 允许的重复 |
|---|---|---|
| 安装实例 | 装配内的实例名 | 同一不可变设计可安装多次 |
| 电极实体 | 实例名、局部实体名 | 不同实例可用相同局部名称 |
| 电势组 | 实例名、局部组名 | 同一实例内的多块实体可共组。跨实例同名或当前等电势不能推断共用驱动 |
| 观测面 | `plane.key` 给出实例名和面名 | 不同实例允许同名。复用观测还须核对完整几何定义、方向和覆盖 |

```python
from msdesign.geometry.layout import Instance, Layout
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane

def pair(design):
    shift = Placement(translation_m=(0., 0., .1))
    return Layout("pair", (Instance("first", design), Instance("second", design, shift)))

slot = ObservationPlane.axial("slot", .02, half_widths_m=(.003, .001))
pose = Placement([[0, 0, 1], [1, 0, 0], [0, 1, 0]], [.1, 0., 0.])
installed = slot.placed(pose, instance="second")
assert installed.normal == (1., 0., 0.)
```

## 对接两个部件

[Placement](placement.py) 把局部系映到父系。只接受右手正交旋转和以 m 表示的平移。单点和批量输入的末维均为三个分量，默认须有限。已确认的缺位采样可在点变换时显式传 `allow_absent=True`，仅接受整组三个 NaN。

| 任务 | 方法 |
|---|---|
| 位置、中心、轨迹点 | `pose.position(p)` 旋转再平移，`pose.local_position(p)` 先减平移再逆转 |
| 速度、法向、偏移向量 | `pose.vector(v)` 与 `pose.local_vector(v)` 只旋转 |
| 嵌套安装 | `parent.compose(child)` 先作用子件位姿，再作用父件位姿 |
| 围绕指定原点缩尺 | `scale_points(points, factor=…, origin_m=…)` 与 `plane.scaled(factor, origin_m=…)` 用同一原点。缩放中心和孔径，保持方向。场、时钟和速度的相似条件另由研究确定 |

`check_connection` 接收已在同一坐标系的两个面，两端法向都按传播方向定义。`offset_m` 是预期的下游中心减上游中心，含轴向和横向分量，省略表示重合。分别按 m 和 rad 比较位移残差和夹角，返回这两个量。另核孔径、传播顺序和场覆盖。旧仓[实测 OA–MR 接口](https://github.com/Bibibabibobi96/mass_spectrometry/commit/92487fa0699192a3ec77ce4237fc6ae3aee795ea)有约 2.0197 mm 横向偏移，应写明方向，不能放宽公差吸收它。

## 定义观测面

[ObservationPlane](shapes.py) 用三维中心和有向单位法向定义。正 z 面可直接用 `axial(name, z_m, center_xy_m=…)`，只有这种方向允许读取 `plane.z_m` 用于轴向计算。倾斜面或反向面直接指定 `normal`。圆孔给半径。矩形给两个正半宽和垂直于法向的单位第一轴 `width_axis`，第二轴取法向叉乘第一轴。两类孔径互斥，都省略表示无限平面。

`signed_distance_m` 判断在哪一侧。`in_aperture` 只判横向投影，包含孔径边缘。点在孔径内不能证明穿面或撞击。装配变换时同时变换中心、法向和矩形第一轴。存储和比较保留这些定义，禁止只取中心的一个分量。

## 电极与投影

实例的 `electrodes` 只列真实电极实体。仿真区域和抽样条件由用途各自定义，不放进电极列表。[Electrode](electrodes.py) 表示局部 z 向挤出体。截面用单个半径或两个矩形半宽。内外截面须同形且内尺寸逐项更小。切除盒用三维中心和三个正的全长。`bounds_m` 给出切除前外包络，`contains` 只算严格内部，排除边界、孔和切除盒。只支持平移的输出通过 `layout.translated_electrodes()` 同步移动实体和切除盒，遇到旋转即停止。

CAD 实体、SIMION 离散节点、COMSOL 域和边界选择分别核验。检查内部点、孔中心、孔边两侧、薄壁和跨实例接缝。接触和体积交叠分别判断。实体数量与包围盒相同也可能堵孔。透明理想网面、真实丝网和开孔实体具有不同截获机制。更改尺寸时同时检查局部细化区和场覆盖。
