"""Install the local IP frame for joint studies."""

from ....geometry.placement import Placement


IP_COMPATIBLE_FRAME = Placement([[0, 0, -1], [1, 0, 0], [0, -1, 0]], [0, 0, 0.0098])
