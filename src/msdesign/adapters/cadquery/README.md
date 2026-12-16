# CadQuery 与 STEP

[投影和重开](step.py) 使用同一部件定义、实例名和位姿。计算输入用 m，STEP 采用 mm。先在仓外选择新文件，避免覆盖已有成果。另开进程重新构造同一设计并重读，避免只检查仍在内存里的几何。

要输出单个 STEP，先安装 `python -m pip install ".[cad]"`。把下例路径替换为仓外新文件。直接从装配取得示例仪器，无需研究脚本或粒子源。

```python
from pathlib import Path
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import coaxial_example
from msdesign.adapters.cadquery import export_step
instrument = coaxial_example()
export_step(instrument, Path.home() / "oa_sr_example.step")
```

另开进程重新构造同一设计并读文件，核对真实形状。输出依次为干涉、接触、最小正间隙及对应实体。

```python
from pathlib import Path
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import coaxial_example
from msdesign.adapters.cadquery import cold_read, geometry_relations
instrument = coaxial_example()
solids = cold_read(Path.home() / "oa_sr_example.step", instrument)
print(len(solids), geometry_relations(solids, cross_instance_only=False))
```

`geometry_relations` 默认只查跨实例关系。查部件内部用上面的 `False`。接触、体积干涉、最小正间隙分别报告；穿孔还要核孔中心和截面。电子枪和 EI 分别使用专用导出及冷读入口，检查灯丝手性、独立导体和贯通孔。成功导出不证明电势边界或离子传输。
