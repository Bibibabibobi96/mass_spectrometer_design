"""Estimate a width on an explicit axis. The caller chooses the clock, window and calibration."""

from math import log, sqrt
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, real64
from .population import Tally, tally


class Profile(NamedTuple):
    sample: Tally
    edges: np.ndarray
    density: np.ndarray

    @property
    def centers(self):
        return self.edges[:-1] + .5 * np.diff(self.edges)


def histogram(values, *, weights, edges) -> Profile:
    """Weight per axis unit, including the last right endpoint. Never drop tails implicitly."""
    x, w, edges = array64(values), array64(weights), array64(edges)
    sample = tally(w)
    if x.shape != w.shape or not sample.weight:
        raise ValueError("分箱须逐行对应权重，且总权重须为正")
    if edges.ndim != 1 or len(edges) < 2 or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("须明确给出严格递增的分箱边界")
    if x.min() < edges[0] or x.max() > edges[-1]:
        raise ValueError("分箱未覆盖全部给定样本")
    # Bin independently so a small tail does not disappear in a cumulative subtraction.
    bins = np.searchsorted(edges[1:-1], x, side="right")
    total = np.bincount(bins, weights=w, minlength=len(edges)-1)
    with np.errstate(over="raise", invalid="raise"):
        density = total / np.diff(edges)
    return Profile(sample, immutable(edges), immutable(density))


class Peak(NamedTuple):
    mode: float
    level: float
    left: float
    right: float

    @property
    def fwhm(self):
        return self.right - self.left


def half_height(axis, signal, *, background) -> Peak:
    """Linear interpolation on one isolated peak above an explicit constant background."""
    x, y = array64(axis), array64(signal)
    base = real64(background)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3 or np.any(x[1:] <= x[:-1]):
        raise ValueError("峰形需要至少三个严格递增且与信号对应的坐标")
    top = int(np.argmax(y))
    level = .5 * float(y[top]) + .5 * base
    if not base < level < y[top] or np.count_nonzero(y == y[top]) != 1:
        raise ValueError("须有高于背景的唯一峰顶")
    above = np.flatnonzero(y >= level)
    lo, hi = above[0], above[-1]
    if lo == 0 or hi == len(y)-1:
        raise ValueError("窗口截断，半高两侧都须有低于半高的样本")
    if (np.any(np.diff(y[lo:top+1]) < 0) or np.any(np.diff(y[top:hi+1]) > 0)
            or y[lo] == y[lo+1] == level or y[hi] == y[hi-1] == level):
        raise ValueError("多峰或半高交点不唯一，请先明确单峰窗口或拟合模型")

    def crossing(i, j):
        fraction = (level - y[i]) / (y[j] - y[i])
        return float(x[i] + fraction * (x[j] - x[i]))

    left, right = crossing(lo-1, lo), crossing(hi+1, hi)
    if not left < x[top] < right:
        raise ValueError("坐标精度不足以确定半高宽")
    return Peak(float(x[top]), level, left, right)


def gaussian_fwhm(sigma) -> float:
    """Gaussian model only. This does not measure a sampled peak."""
    s = real64(sigma)
    if s < 0:
        raise ValueError("标准差不得为负")
    return real64(2 * sqrt(2 * log(2)) * s)


def square_law_resolution(*, effective_time_s, time_fwhm_s) -> float:
    """Narrow-peak time equivalent for a calibrated mass-to-charge ratio proportional to T²."""
    t, width = real64(effective_time_s), real64(time_fwhm_s)
    if min(t, width) <= 0:
        raise ValueError("有效飞行时间和时间半高全宽须为正")
    return real64(.5 * t / width)
