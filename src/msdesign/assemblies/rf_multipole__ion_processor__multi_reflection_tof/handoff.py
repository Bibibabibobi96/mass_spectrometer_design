"""IP 局部坐标系在联合研究中的安装位姿。"""

from ...geometry.placement import Placement


IP_COMPATIBLE_FRAME = Placement([[0, 0, -1], [1, 0, 0], [0, -1, 0]], [0, 0, 0.0098])
