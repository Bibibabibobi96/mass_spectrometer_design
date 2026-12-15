# MSDesign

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
print((obs.time_s[0]-source.time_s[0])*1e9, obs.velocity_m_s[0,2], transmission(source, obs))
```

用 Python 3.11 在独立环境执行 `python -m pip install .`。上例预期约 1417.357 ns、12994.204 m/s、传输率 1。参考追踪限真空静态轴向单调分段。需要离线读写时安装 `python -m pip install ".[io]"`，在仓外空工作区接着运行。

```python
from msdesign.store import write_observations
write_observations("oa_run", source, obs)
```

在同一工作目录另启 Python 即可重算。

```python
from msdesign.store import read_observations
from msdesign.analysis.beam import transmission
source, obs = read_observations("oa_run")
print(transmission(source, obs))
```
