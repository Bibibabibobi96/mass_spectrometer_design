# MSDesign

用 Python 设计质谱部件，把它们放入同一实验坐标系，计算并复用粒子观测。可以单独研究 RF 多极杆、正交加速器（OA）、反射器、离子处理器与电子源，也可以检查装配中的位置、时钟和传输。各模型的支持范围随部件而异。

用桌面编辑仪器、模拟场和粒子运动、扫描优化、分析探测信号或交付 STEP，请看[独立桌面应用](apps/desktop/README.md)。Windows 便携包解压后运行 `MSDesign.exe`。参考计算可离线使用，商业计算需要本机安装和许可。下方的科学库使用不需要安装桌面程序。

## 第一次计算

在独立的 Python 3.11 或更高版本环境里，从仓根运行 `python -m pip install .`。进入仓外空目录，运行以下代码。位置用 m，时间用 s，电势用 V。

```python
from msdesign import particles, physics, tracing
from msdesign.fields.electric import AxialField
from msdesign.geometry.shapes import ObservationPlane
from msdesign.analysis.beam.passage import transmission

source = particles.ParticleRelease(
    species=physics.ion(mass_u=100., charge_state=1),
    particle_id=[17], weight=[1.], time_s=[0.],
    position_m=[[0., 0., .001]], velocity_m_s=[[0., 0., 0.]])
field = AxialField.from_potentials((0., .004, .010, .012), (100., 50., 0., 0.))
plane = ObservationPlane.axial("exit", field.edges_m[-1], "oa")
flight = tracing.trace_axial(source, field, planes=(plane,), duration_s=5e-6)
obs = flight.observation.select(plane=plane, direction=1)
print(obs.tof_s()[0]*1e9, obs.velocity_m_s[0, 2], transmission(source, obs))
```

预期约 **1417.357 ns、12994.204 m/s、1.0**。该粒子从第一段内部静止出生，实际经历 87.5 V 的电势降。本例仅覆盖真空、静态、沿轴单调运动。要比较更多粒子，请保留完整出生母群。

## 不打开桌面程序，保存并重算一个工况

下面在仓外空目录创建一个双平板工程，再用桌面程序共用的入口读回。这个例子只需要上面的基本安装，使用理想轴向场，忽略边缘场。

```python
from msdesign.application import projects, simulation
from msdesign.application.conditions import axial_example

design, drives, study = axial_example()
record = projects.project(design, {"Base": projects.condition(drives, study)}, "Base")
projects.save_project("plates.msproj.json", record)
model, table, condition, search = projects.inputs(projects.open_project("plates.msproj.json"))
result = simulation.run(model, table, condition)
print(result["birth_id"], result["hit_id"], result["metrics"]["transmission"])
```

预期出生和到达 ID 都是 `[1 2 3 4]`，传输率为 `1.0`。可以在桌面程序中打开同一个 `plates.msproj.json`。这个工况没有扫描，读回的 `search` 为 `None`。

如需保留本机任务和报告，在仓根运行 `python -m pip install ".[execution,io]"`。用 `msdesign.application.jobs.review` 预览。确认提交后，`start` 返回任务目录和是否新启动的标志。用该目录查询 `status`，完成后用 `result` 读取报告。工程文件只保存输入。跨机传递场图、外部 STEP 或报告见[工程交换](apps/desktop/README.md#save-and-transfer-work)。

## 继续使用

从[任务导航](docs/navigation.md)选择下一步。要保存刚才的结果，选「研究与计算」。要查看某个部件能做什么，直接选该部件。

从仓根按需要安装 `python -m pip install ".[io]"`（科学表与场图读写）、`python -m pip install ".[spectra]"`（mzML 读写）、`python -m pip install ".[cad]"`（CAD 实体和表面离散）、`python -m pip install ".[plot]"`（二维图）、`python -m pip install ".[scene]"`（三维图）或 `python -m pip install ".[test]"`（开发测试）。例如 `python -m pip install ".[plot,scene,cad]"` 同时安装两种绘图工具及造型内核。研究实例和文档随 Git 源码查阅。商业软件、历史模型、原始数据和批次工作区在仓外。
