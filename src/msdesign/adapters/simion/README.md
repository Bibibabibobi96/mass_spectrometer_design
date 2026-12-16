# SIMION 技术入口

只从已有轨迹选择新的离线观测面时，先查记录覆盖范围。改动原生记录方式、控制或碰撞实体时需重新判断。商业程序和种子 IOB 在仓外，实际启动由传入的运行对象安排。

| 任务 | 直接进入 |
|---|---|
| 核对已有记录并转换为 SI 观测 | [轨迹提取](trajectories.py) |
| 生成工作文件或核对路径、数值与 Lua 格式 | [请求与命令](requests.py) · [输入编码](inputs.py) |
| 改 GEM、PA、格距、响应电压、区域顺序或排查文件路径 | [电势阵列](potential_arrays.md) |
| 查 FLY2、Lua 时钟、记录、穿面、原生停止与完成 | [粒子飞行](particle_flight.md) |

GEM 定义离散几何，[prepare.lua](prepare.lua) 准备场，[launch.lua](launch.lua) 组织原生入口。只拿到投影时先查实体是否完整，[单反射投影](single_reflection.py) 仅用于几何核对，不能充当已求解场。

准备请求与飞行请求分开。`preparation_key` 看实际几何文本、程序、电压与求解条件。`flight_key` 绑定飞行输入，离线提取的面不改变此处的 Fly。
