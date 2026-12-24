"""Time and analysis layers. Input ordering, bin membership and statistics belong to the caller."""

import numpy as np

from ...physics.quantities import array64, real64, vector
from ...measurement.spectra import BinnedSpectrum, CentroidSpectrum, SampledSpectrum
from .. import style as s
from ...tracing.motion import SampledTrack, breaks


def history(ax, time_s, values, *, label, max_gap_s, unit="µs", origin_s=0.,
            role="recorded", hold=False, **style):
    """Pass the track for motion or timestamps for signals. Hold only piecewise-constant inputs."""
    track = time_s if isinstance(time_s, SampledTrack) else None
    t, y = (track.time_s if track is not None else array64(time_s)), s.values(values)
    if t.ndim != 1 or t.shape != y.shape:
        raise ValueError("Expected one value per experiment time")
    cuts = breaks(t, max_gap_s) if track is None else track.breaks(max_gap_s)
    x = (t-real64(origin_s))*s.TIME[unit]
    options = dict(color=s.TRACK, linewidth=1.4, linestyle=s.LINE[role],
                   drawstyle="steps-post" if hold else "default")
    if cuts is None:
        return ax.plot(x, y, label=label, **(options | style | dict(marker=".", linestyle="none")))[0]
    endpoints = np.r_[0, cuts, len(t)]
    singles = np.flatnonzero(np.diff(endpoints) == 1)
    if singles.size:
        options.update(marker=".", markevery=(endpoints[singles]+singles).tolist())
    return ax.plot(np.insert(x, cuts, np.nan), np.insert(y, cuts, np.nan),
                   label=label, **(options | style))[0]


def intervals(ax, bounds, rows, *, label, factor=1., **style):
    """One pickable interval per supplied row, including coincident alternatives."""
    x, y, k = array64(bounds), array64(rows), real64(factor)
    if (k <= 0 or y.ndim != 1 or x.shape != (len(y), 2) or np.any(x[:, 0] > x[:, 1])):
        raise ValueError("Supply ordered bounds and one display coordinate per row")
    options = dict(color=s.TRACK, linewidth=2., picker=True, capstyle="round")
    return ax.hlines(y, x[:, 0]*k, x[:, 1]*k, label=label, **(options | style))


def spectrum(ax, result, *, label, factor=1., **style):
    """One artist per spectrum. Artist order retains the source rows, even on decreasing axes."""
    k = real64(factor)
    if k <= 0 or result.flags:
        raise ValueError("Select unflagged data and a positive display scale")
    x, y = result.x*k, result.values
    options = dict(label=label, color=s.TRACK, linewidth=1.4, picker=True) | style
    if isinstance(result, BinnedSpectrum):
        return ax.stairs(y/k if result.measure == "density" else y, x, baseline=None, **options)
    if isinstance(result, CentroidSpectrum):
        return ax.vlines(x, 0., y, **options)
    if isinstance(result, SampledSpectrum):
        return ax.plot(x, y, **options)[0]
    raise ValueError("Expected a spectrum")


def profile(ax, result, *, label, factor=1., **style):
    """Plot an existing weighted density. Axis conversion must preserve the bin integrals."""
    k = real64(factor)
    if k <= 0:
        raise ValueError("Expected a positive axis conversion factor")
    options = dict(color=s.TRACK, linewidth=1.4, baseline=None)
    return ax.stairs(result.density/k, result.edges*k, label=label, **(options | style))


def density(ax, x_edges, y_edges, values, *, scale, label, **style):
    """Already computed values in display units indexed [x bin, y bin]. No rebinning."""
    x, y = array64(x_edges), array64(y_edges)
    a = s.values(values)
    if (any(e.ndim != 1 or len(e) < 2 or np.any(np.diff(e) <= 0) for e in (x, y))
            or a.shape != (len(x)-1, len(y)-1)):
        raise ValueError("Supply increasing bin edges and one value per (x, y) bin")
    options = dict(rasterized=True, picker=True)
    return ax.pcolormesh(x, y, a.T, shading="flat", cmap=scale.cmap, label=label,
                         vmin=scale.limits[0], vmax=scale.limits[1], **(options | style))


def acceptance(ax, result, *, bound, scale, label, factors=(1., 1.), **style):
    """One polygon per occupied cell. Pick index i maps to result.sample_cells == i."""
    from matplotlib.collections import PolyCollection

    kx, ky = vector(factors, 2)
    if len(result.edges) != 2 or min(kx, ky) <= 0 or bound not in ("lower", "upper"):
        raise ValueError("Specify a 2D acceptance bound and positive axis factors")
    x, y = result.edges
    i, j = result.cells.T
    vertices = np.stack((x[i[:, None]+[0, 1, 1, 0]]*kx, y[j[:, None]+[0, 0, 1, 1]]*ky), axis=-1)
    options = dict(picker=True, edgecolors="none", rasterized=True)
    layer = PolyCollection(vertices, array=getattr(result, bound), cmap=scale.cmap,
                           clim=scale.limits, label=label, **(options | style))
    return ax.add_collection(layer)
