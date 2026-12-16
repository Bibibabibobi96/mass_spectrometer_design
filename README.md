# MSDesign

用 Python 描述质谱仪、计算粒子飞行并复用已有观测。先跑一个不用商业软件的正交加速器（OA）例子，再看 [如何重读及比较结果](docs/usage.md)、[哪些结果经过验证](docs/validation.md) 或 [为什么这样组织代码](docs/design.md)。

## 第一次计算

在独立的 Python 3.11 或更高版本环境里，从仓根运行 `python -m pip install .`。进入仓外空目录，运行以下代码。位置用 m，时间用 s，电势用 V。

```python
from msdesign import particles, physics, tracing
from msdesign.components import orthogonal_accelerator as oa
from msdesign.analysis.beam import transmission

source = particles.particle_release(
    species=physics.ion(mass_u=100., charge_state=1),
    particle_id=[17], weight=[1.], time_s=[0.],
    position_m=[[0., 0., .001]], velocity_m_s=[[0., 0., 0.]])
field = oa.two_zone_field(gaps_m=(.004, .006), potentials_v=(100., 50., 0.), drift_m=.002)
obs = tracing.trace_reference(source, field=field, plane_z_m=.012, direction=1, duration_s=5e-6)
print(obs.tof_s(source)[0]*1e9, obs.velocity_m_s[0, 2], transmission(source, obs))
```

预期约 **1417.357 ns、12994.204 m/s、1.0**。该粒子从第一段内部静止出生，实际经历 87.5 V 的电势降。本例仅覆盖真空、静态、沿轴单调运动。要比较更多粒子，请保留完整出生母群。

## 接下来做什么

| 目标 | 入口 |
|---|---|
| 保存、重读、选择有效面和方向，判断能否复用 | [操作指南](docs/usage.md) |
| 查 MR 原版与 0.6 倍、RF 及 COMSOL 能力边界 | [验证范围](docs/validation.md) |
| 改部件、装配、追踪或适配器 | [设计说明](docs/design.md) |
| 查看聚焦条件、RF 幅值和缩尺假设 | [理论速查](docs/theory.md) |
| 运行版本化研究例 | 先检出对应版本的 [research](research)，备齐输入。大模型、历史数据和厂商软件不在发行包内 |

可选读写依赖通过 `python -m pip install ".[io]"` 安装。开发依赖用 `python -m pip install ".[test]"` 安装。

三区 OA 和单反射 TOF 的[解析与 STEP 示例](docs/usage.md#独立部件与联合飞行)可在仓外运行。IP、电子枪和 EI 的[验证范围](docs/validation.md#离子处理器与电子源)区分了历史摘要、离线计算与真实轨迹。
