"""Named independent inputs and the installed groups they drive."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import fsum
from types import MappingProxyType
from typing import get_args

from ..physics.quantities import real64
from .drive import Drive, PulseDrive, StaticDrive, breaks_s


Channel = tuple[str, str]


def channel_key(key):
    if type(key) is not tuple or len(key) != 2 or any(type(s) is not str or not s.strip() for s in key):
        raise ValueError("通道须由实例名和局部通道名共同指定")
    return key


@dataclass(frozen=True)
class Connection:
    offset_v: float
    gains: Mapping[Channel, float]

    def __post_init__(self):
        if not isinstance(self.gains, Mapping):
            raise ValueError("须按独立输入名提供接线系数")
        gains = {channel_key(k): real64(v) for k, v in self.gains.items()}
        if not all(gains.values()):
            raise ValueError("未连接的输入应省略")
        object.__setattr__(self, "offset_v", real64(self.offset_v))
        object.__setattr__(self, "gains", MappingProxyType(gains))


@dataclass(frozen=True)
class DriveTable:
    """Direct voltages, or one nonrecursive layer of named linear connections."""

    channels: Mapping[Channel, Drive]
    wiring: Mapping[Channel, Connection] | None = None

    def __post_init__(self):
        if not isinstance(self.channels, Mapping):
            raise ValueError("须按通道名提供驱动")
        items = {channel_key(k): d for k, d in self.channels.items()}
        if any(type(d) not in get_args(Drive) for d in items.values()):
            raise ValueError("各通道须显式指定电压波形，接地使用 StaticDrive(0)")
        object.__setattr__(self, "channels", MappingProxyType(items))
        if self.wiring is not None:
            if not isinstance(self.wiring, Mapping):
                raise ValueError("须按电势组名提供接线")
            rows = {channel_key(k): v for k, v in self.wiring.items()}
            if (any(type(row) is not Connection for row in rows.values())
                    or any(rows[k] != Connection(0., {k: 1.}) for k in rows.keys() & items.keys())):
                raise ValueError("须显式区分电势组与独立输入")
            if {k for row in rows.values() for k in row.gains} != items.keys():
                raise ValueError("接线引用须完整对应所有独立输入")
            object.__setattr__(self, "wiring", MappingProxyType(rows))

    @classmethod
    def assemble(cls, *tables, shared: Mapping[Channel, Channel] | None = None):
        """Join installed wiring once. An explicit alias means one physical supply."""
        inputs, rows = {}, {}
        for table in tables:
            if inputs.keys() & table.channels.keys() or rows.keys() & table.groups:
                raise ValueError("安装输入或电极组重复")
            inputs.update(table.channels)
            rows.update(table.wiring if table.wiring is not None else
                        {k: Connection(0., {k: 1.}) for k in table.channels})
        if not rows:
            raise ValueError("装配缺少驱动")
        if not shared:
            return cls(inputs, rows if any(t.wiring is not None for t in tables) else None)
        if (not shared.keys() <= inputs.keys() or not set(shared.values()) <= inputs.keys() - shared.keys()
                or any(inputs[k] != inputs[v] for k, v in shared.items())):
            raise ValueError("共用电源须直接指向同一生效波形的独立输入")
        for group, row in rows.items():
            gains = {shared.get(k, k): gain for k, gain in row.gains.items()}
            if len(gains) != len(row.gains):
                raise ValueError("同一电极重复接入共用电源，须直接给出合并系数")
            rows[group] = Connection(row.offset_v, gains)
        return cls({k: d for k, d in inputs.items() if k not in shared}, rows)

    @property
    def groups(self):
        return (self.channels if self.wiring is None else self.wiring).keys()

    def require_channels(self, keys):
        difference = self.groups ^ set(keys)
        if difference:
            raise ValueError(f"驱动与响应通道不对应 {sorted(difference)}")

    def updated(self, changes):
        changes = dict(changes)
        if not changes.keys() <= self.channels.keys():
            raise ValueError("只能更改已绑定的通道")
        return replace(self, channels=self.channels | changes)

    @property
    def breaks_s(self):
        return breaks_s(self.channels.values())

    def _connect(self, values, *, increment=False):
        if self.wiring is None:
            return values
        return {key: real64(fsum([0. if increment else row.offset_v,
                                  *(gain*values[k] for k, gain in row.gains.items())]))
                for key, row in self.wiring.items()}

    def voltages_v(self, time_s):
        t = real64(time_s)
        return self._connect({key: d.amplitude_v if type(d) is StaticDrive else real64(d.voltage_v(t))
                              for key, d in self.channels.items()})

    def response_settings(self, reference_v, steps_v):
        """Physical electrode settings for baseline and one changed input per solve."""
        if set(reference_v) != self.channels.keys() or set(steps_v) != self.channels.keys():
            raise ValueError("须逐输入指定参考电压和非零步长")
        base = {k: real64(v) for k, v in reference_v.items()}
        baseline = self._connect(base)
        endpoints = {}
        for key in base:
            value = real64(base[key]+real64(steps_v[key]))
            endpoint = self._connect(base | {key: value})
            if endpoint == baseline:
                raise ValueError("响应步长未改变电极电压")
            endpoints[key] = endpoint
        return baseline, endpoints

    def rectangular_basis(self):
        """One base setting plus a difference for each distinct finite pulse window."""
        baseline, windows = {}, {}
        for key, drive in self.channels.items():
            if isinstance(drive, StaticDrive):
                baseline[key] = drive.amplitude_v
            elif isinstance(drive, PulseDrive) and drive.stop_s is not None:
                baseline[key] = drive.bias_v
                edges = iter(drive.breaks_s)
                if drive.amplitude_v:
                    for window in zip(edges, edges):
                        windows.setdefault(window, {})[key] = drive.amplitude_v
            else:
                raise ValueError("矩形响应分解只支持静态或有限矩形脉冲")
        return self._connect(baseline), {
            edge: self._connect(dict.fromkeys(baseline, 0.) | entries, increment=True)
            for edge, entries in sorted(windows.items())}
