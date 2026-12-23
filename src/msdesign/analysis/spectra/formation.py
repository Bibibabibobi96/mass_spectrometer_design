"""Construct spectra from observations. No particle identities or simulated hardware states."""

from dataclasses import replace

import numpy as np

from ...physics.quantities import Axis, array64, integer, real64
from ...physics.signals import Intervals, Waveform
from ...physics.spectra import BinnedSpectrum, SampledSpectrum, TimeCodes, relative_s


def counts(record: TimeCodes, edges, *, origin_tick, reference, condition=None, polarity=None, exposure_s=None):
    """Integer edges are absolute. The final edge, like a gate closing, excludes its tick."""
    e = np.asarray([integer(i) for i in edges], dtype=np.int64)
    if (record.overflow or len(e) < 2 or np.any(e[1:] <= e[:-1]) or int(e[0]) < record.start
            or int(e[-1]) > record.stop or not reference):
        raise ValueError("Require complete coverage without overflow, increasing edges and a trigger")
    i = np.searchsorted(record.ticks, e, side="left")
    note = f"clock {record.clock} zero {origin_tick} excluded left={i[0]} right={len(record.ticks)-i[-1]}"
    return BinnedSpectrum(Axis("flight_time", "s", (reference,)), relative_s(e, record.clock, origin_tick),
                          np.diff(i), "count", "total", (record.origin,), condition, polarity, exposure_s,
                          processing=(note,))


def sampled(wave: Waveform, origin, *, reference, condition=None, polarity=None, trigger_s=None):
    if wave.channel != origin.channel or wave.scope != "hardware" or not reference:
        raise ValueError("Require a recorded waveform on the stated channel")
    axis, x, history = "time", wave.time_s, ()
    if trigger_s is not None:
        axis, x = "flight_time", x-real64(trigger_s)
        history = (f"trigger {trigger_s} s",)
    return SampledSpectrum(Axis(axis, "s", (reference,)), x, wave.values, wave.unit,
                           "mean" if wave.aperture_s else "sample", (origin,), condition, polarity,
                           exposure_s=wave.aperture_s or None, processing=history)


def scan(readings: Intervals, origin, *, axis, settings, condition=None, polarity=None):
    """Each setting belongs to one actual dwell, even when the scan runs backwards."""
    if origin.channel != readings.channel:
        raise ValueError("Wrong acquisition channel")
    total = readings.unit in ("count", "C")
    values = readings.values
    if readings.unit == "count":
        if not np.all((values == np.trunc(values)) & (values < 2**53)):
            raise ValueError("Require exact recorded counts")
        values = values.astype(np.int64)
    return SampledSpectrum(axis, settings, values, readings.unit, "total" if total else "mean",
                           (origin,), condition, polarity, exposure_s=readings.stop_s-readings.start_s,
                           coordinates=((Axis("start", "s"), readings.start_s),))


def complete(s):
    if s.flags or not np.isfinite(s.values).all():
        raise ValueError("Select an unflagged, continuously observed interval")


def density(s: BinnedSpectrum):
    """Numerator unit is unchanged. Density denominator is one unit of the current axis."""
    if not isinstance(s, BinnedSpectrum) or s.measure != "total":
        raise ValueError("Expected bin totals")
    return replace(s, values=s.values/np.abs(np.diff(s.x)), measure="density",
                   processing=s.processing+("density",))


def rebin(s: BinnedSpectrum, edges, *, assume_uniform=False):
    """Keep coverage. Splitting a bin needs an explicit within-bin model."""
    complete(s)
    x = array64(edges)
    if (not isinstance(s, BinnedSpectrum) or s.measure not in ("total", "density")
            or len(s.x) < 2 or x.ndim != 1 or len(x) < 2 or s.x[0] != x[0] or s.x[-1] != x[-1]
            or not all(np.ndim(v) == 0 for _, v in s.coordinates) or np.ndim(s.exposure_s)):
        raise ValueError("Require equal full span and no row-dependent metadata")
    direction = 1 if x[-1] > x[0] else -1
    a, b = direction*s.x, direction*x
    if np.any(np.diff(b) <= 0):
        raise ValueError("Nonmonotone edges")
    loc = np.searchsorted(a, b)
    unit = s.unit
    values = s.values if s.measure == "total" else s.values*np.diff(a)
    if np.array_equal(a[loc], b):
        totals = np.add.reduceat(values, loc[:-1])
        if values.dtype.kind == "i" and sum(map(int, values)) != sum(map(int, totals)):
            raise OverflowError("Integer count overflow")
        method = "merge whole bins"
    else:
        if assume_uniform is not True:
            raise ValueError("Use the original events or specify a uniform within-bin distribution")
        knots = np.union1d(a, b)
        i = np.searchsorted(a, knots[:-1], "right")-1
        j = np.searchsorted(b, knots[:-1], "right")-1
        totals = np.bincount(j, weights=values[i]*(np.diff(knots)/np.diff(a)[i]))
        if unit == "count":
            unit = "expected"
        method = "uniform split"
    y = totals if s.measure == "total" else totals/np.diff(b)
    return replace(s, x=x, values=y, unit=unit, processing=s.processing+(method,))


def matched(a, b, *, along=()):
    """Compare the physical axes, instrument channels and non-reduced conditions."""
    return (type(a) is type(b) and a.axis == b.axis and np.array_equal(a.x, b.x)
            and (a.condition, a.unit, a.measure, a.polarity) == (b.condition, b.unit, b.measure, b.polarity)
            and {o.channel for o in a.origins} == {o.channel for o in b.origins}
            and len(a.coordinates) == len(b.coordinates)
            and all(k == h and (k in along or np.array_equal(v, w))
                    for (k, v), (h, w) in zip(a.coordinates, b.coordinates)))


def combine(spectra, *, method, along=()):
    """Combine distinct observations on an explicitly matched grid. Never infer alignment."""
    first, *rest = spectra
    group = [first, *rest]
    along = tuple(along)
    if (not isinstance(first, (BinnedSpectrum, SampledSpectrum)) or not first.condition or first.unit == "unknown"
            or not set(along) <= set(dict(first.coordinates))):
        raise ValueError("Require sampled or binned readings under a stated condition")
    for s in group:
        complete(s)
        if not s.origins or not matched(first, s, along=along):
            raise ValueError("Match sources, conditions, axes, polarity and measures first")
    origins = tuple(o for s in group for o in s.origins)
    unit, measure = first.unit, first.measure
    exposure = None
    if method in ("sum", "rate"):
        if measure != "total" or unit == "relative":
            raise ValueError("Only totals are additive")
        y = first.values.copy()
        for s in rest:
            y += s.values
            if unit == "count" and np.any(y < 0):
                raise OverflowError("Integer count overflow")
        if all(s.exposure_s is not None for s in group):
            exposure = sum(s.exposure_s for s in group)
        if method == "rate":
            if exposure is None:
                raise ValueError("No exposure evidence")
            y, unit, measure = y/exposure, ("A" if unit == "C" else unit+"/s"), "rate"
    elif method == "mean":
        y = np.mean([s.values for s in group], axis=0, dtype=float)
        if unit == "count":
            unit = "expected"
    else:
        raise ValueError("Specify sum, rate per pooled exposure or equal-weight mean")
    step = method + (f" across {tuple(along)}" if along else "")
    return replace(first, values=y, unit=unit, measure=measure, exposure_s=exposure, origins=origins,
                   coordinates=tuple((a, v) for a, v in first.coordinates if a not in along),
                   processing=tuple(dict.fromkeys(p for s in group for p in s.processing))+(step,))
