"""Spatial layers in a single explicit plane. Only the view sets up the axes."""

import numpy as np

from ...physics.quantities import array64, real64
from .. import style as s


class Section:
    """One view on caller-owned axes. Supply local section arrays or project world points."""

    def __init__(self, ax, frame, *, u_limits_m, v_limits_m, title, labels=("u", "v"), unit="mm"):
        self.ax, self.frame, self.factor = ax, frame, s.LENGTH[unit]
        s.axes(ax, title=title, xlabel=f"{labels[0]} ({unit})", ylabel=f"{labels[1]} ({unit})")
        ax.set(aspect="equal", xlim=np.multiply(u_limits_m, self.factor),
               ylim=np.multiply(v_limits_m, self.factor))
        ax.set_autoscale_on(False)

    def project(self, xyz_m):
        """Projection, not evidence that a particle crossed this plane."""
        return self.frame.local_position(xyz_m)[..., :2]*self.factor

    def _grid(self, u_m, v_m, values):
        u, v = array64(u_m), array64(v_m)
        if any(a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0) for a in (u, v)):
            raise ValueError("Provide two strictly increasing axes with at least two nodes")
        a = s.values(values)
        if a.shape != (len(v), len(u)):
            raise ValueError("Expected section rows v, columns u")
        return u*self.factor, v*self.factor, np.ma.masked_invalid(a)

    def scalar(self, u_m, v_m, values, *, scale, label, **style):
        """Sample tiles. Keep missing locations transparent and bounded by the sample domain."""
        x, y, field = self._grid(u_m, v_m, values)
        def edges(a):
            return np.r_[a[0], a[:-1]+np.diff(a)*.5, a[-1]]
        options = dict(rasterized=True, zorder=s.ORDER["field"])
        return self.ax.pcolormesh(edges(x), edges(y), field, shading="flat", cmap=scale.cmap,
                                  vmin=scale.limits[0], vmax=scale.limits[1], label=label, **(options | style))

    def contours(self, u_m, v_m, values, *, levels, label, **style):
        options = dict(colors=s.EDGE, linewidths=.9, zorder=s.ORDER["vector"])
        layer = self.ax.contour(*self._grid(u_m, v_m, values), levels=levels,
                                corner_mask=False, **(options | style))
        layer.set_label(label)
        return layer

    def material(self, u_m, v_m, signs, *, label, **style):
        options = dict(colors=[s.METAL], alpha=1., zorder=s.ORDER["material"])
        layer = self.ax.contourf(*self._grid(u_m, v_m, signs), levels=[-np.inf, 0],
                                 corner_mask=False, **(options | style))
        layer.set_label(label)
        return layer

    def vectors(self, u_m, v_m, world_vectors, *, reference, length_m, label, **style):
        """Reference magnitude maps to a fixed in-plane length, even after thinning."""
        ref, length = real64(reference), real64(length_m)
        a = s.values(world_vectors)
        if min(ref, length) <= 0 or a.shape != (len(v_m), len(u_m), 3):
            raise ValueError("Specify a positive arrow scale and one vector per node")
        local = self.frame.local_vector(a, allow_absent=True)
        options = dict(color=s.INK, pivot="mid", zorder=s.ORDER["vector"])
        return self.ax.quiver(np.multiply(u_m, self.factor), np.multiply(v_m, self.factor),
                              local[..., 0], local[..., 1], angles="xy", scale_units="xy",
                              scale=ref/(length*self.factor), label=label, **(options | style))

    def region(self, uv_m, *, role, label, **style):
        """Local cut polygon supplied by geometry. An empty intersection draws nothing."""
        uv = array64(uv_m)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError("Region needs ordered local (u, v) vertices")
        options = dict(color=s.PALETTE[2], linestyle=s.REGION[role], linewidth=1.2,
                       zorder=s.ORDER["region"], marker="." if len(uv) == 1 else None)
        closed = np.concatenate((uv, uv[:1])) * self.factor
        return self.ax.plot(*closed.T, label=label, **(options | style))[0]

    def points(self, xyz_m, *, label, event="sample", values=None, scale=None, **style):
        """Add projected measurements, nodes, births, events or snapshots in original row order."""
        xy = self.project(xyz_m).reshape(-1, 2)
        options = dict(marker=s.EVENT[event], s=10 if event == "sample" else 36,
                       zorder=s.ORDER["selected" if event == "selected" else "event"], picker=True)
        if scale is None and values is None:
            options["color"] = (s.SELECTED if event == "selected" else
                                s.CONFLICT if event == "stop" else s.TRACK)
            if event in ("birth", "estimate", "selected"):
                options["facecolors"] = "none"
                options["edgecolors"] = style.pop("color", options.pop("color"))
        elif scale is None or np.shape(values) != (len(xy),):
            raise ValueError("Point coloring requires one scalar per point and its scale")
        else:
            options.update(c=s.values(values), cmap=scale.cmap,
                           vmin=scale.limits[0], vmax=scale.limits[1])
        return self.ax.scatter(*xy.T, label=label, **(options | style))

    def reference(self, xyz_m, *, label, **style):
        """Project one open design path or section axis without closing it."""
        xy = self.project(s.reference_points(xyz_m))
        options = dict(color=s.PALETTE[2], linestyle=s.LINE["ideal"], zorder=s.ORDER["edge"])
        return self.ax.plot(*xy.T, label=label, **(options | style))[0]

    def tracks(self, rows, *, label, **style):
        """Return independent handles for paths and isolated samples, either may be absent."""
        from matplotlib.collections import LineCollection

        lines = points = None
        if rows.paths:
            xy = self.project(rows.position_m)
            options = dict(colors=s.TRACK, linewidths=1.2, zorder=s.ORDER["track"])
            lines = LineCollection([xy[a:b] for a, b in rows.paths], label=label, **(options | style))
            self.ax.add_collection(lines, autolim=False)
        isolated = rows.isolated
        if isolated.size:
            points = self.points(rows.position_m[isolated], label=label if lines is None else "_nolegend_",
                                 color=style.get("color", style.get("colors", s.TRACK)))
        return lines, points
