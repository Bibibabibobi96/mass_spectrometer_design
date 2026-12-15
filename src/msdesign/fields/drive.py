"""以绝对实验时刻计算电压。"""

from dataclasses import dataclass, replace
from math import isfinite, pi

import numpy as np


@dataclass(frozen=True)
class StaticDrive:
    amplitude_v: float

    def __post_init__(self):
        if not isfinite(self.amplitude_v):
            raise ValueError("静态电压须有限")

    def voltage_v(self, time_s):
        return np.zeros_like(time_s, dtype=np.float64) + self.amplitude_v


@dataclass(frozen=True)
class RFDrive:
    """振幅为每组从零至峰值，平衡组使用同一时钟和相反符号。"""

    amplitude_v: float
    frequency_hz: float
    phase_rad: float = 0.0
    time_zero_s: float = 0.0
    waveform: str = "sine"

    def __post_init__(self):
        if (not all(map(isfinite, (self.amplitude_v, self.frequency_hz,
                                  self.phase_rad, self.time_zero_s)))
                or self.amplitude_v < 0 or self.frequency_hz <= 0):
            raise ValueError("RF 振幅须非负，频率须为正，时钟参数须有限")
        if self.waveform not in ("sine", "cosine"):
            raise ValueError("RF 波形须为 sine 或 cosine")

    @property
    def period_s(self):
        return 1.0 / self.frequency_hz

    def voltage_v(self, time_s):
        phase = 2 * pi * self.frequency_hz * (np.asarray(time_s) - self.time_zero_s) + self.phase_rad
        wave = np.sin if self.waveform == "sine" else np.cos
        return self.amplitude_v * wave(phase)

    def with_amplitude_v(self, amplitude_v):
        return replace(self, amplitude_v=amplitude_v)


@dataclass(frozen=True)
class PulseDrive:
    """矩形脉冲由实验时钟上的半开区间定义。"""

    amplitude_v: float
    start_s: float
    stop_s: float
    bias_v: float = 0.0

    def __post_init__(self):
        if (not all(map(isfinite, (self.amplitude_v, self.start_s, self.stop_s, self.bias_v)))
                or self.start_s >= self.stop_s):
            raise ValueError("脉冲电压与时钟须有限，且起始须早于结束")

    def voltage_v(self, time_s):
        time_s = np.asarray(time_s)
        return self.bias_v + self.amplitude_v * ((time_s >= self.start_s) & (time_s < self.stop_s))

