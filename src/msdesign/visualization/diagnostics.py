"""Draw into caller-owned Matplotlib axes. Coordinates are SI until display."""

import numpy as np

from ..physics.quantities import real64


def segments(track, max_gap_s):
    gap = real64(max_gap_s)
    if gap <= 0:
        raise ValueError("须指定允许连线的正时间间隔")
    dt = np.diff(track.time_s)
    return np.split(np.arange(len(track.time_s)), 1+np.flatnonzero((dt > gap) | (dt == 0)))


def section_view(ax, frame, u_m, v_m, sections, track, *, max_gap_s, nodes=(), markers=(), windows=()):
    """Local section, selected layers of nodes and projected trial/accepted positions."""
    u, v = np.multiply(u_m, 1000.), np.multiply(v_m, 1000.)
    for label, levels in sections:
        ax.contourf(u, v, levels, levels=[-np.inf, 0], colors=["#d9e3eb"], alpha=.65)
        if np.min(levels) < 0 < np.max(levels):
            ax.contour(u, v, levels, levels=[0], colors=["#43627a"], linewidths=1.3)
        ax.plot([], [], color="#43627a", label=label)
    for label, corners in windows:
        ax.plot(*(frame.local_position(corners)[:, :2].T*1000), "--", lw=1, label=label)
    for label, xyz in nodes:
        ax.scatter(*(frame.local_position(xyz)[:, :2].T*1000), s=12, label=label)
    p = frame.local_position(track.position_m)[:, :2]*1000
    for part in segments(track, max_gap_s):
        line, = ax.plot(*p[part].T, ".-", lw=1.6, ms=3, color="#00887d", picker=4)
        line.set_gid(str(track.particle_id))
    for label, point, symbol in markers:
        ax.scatter(*(frame.local_position(point)[:2]*1000), marker=symbol, s=68, label=label, zorder=5)
    ax.scatter(*p[-1], color="#bf4136", marker="x", s=72, label=track.end.reason.value, zorder=6)
    ax.set(aspect="equal", xlim=(u[0], u[-1]), ylim=(v[0], v[-1]), xlabel="u (mm)", ylabel="v (mm)",
           title=f"ID {track.particle_id}   /   section + projected samples")


def clearance_view(ax, track, clearance_m, *, max_gap_s, events=()):
    values = np.asarray(clearance_m)*1e6
    if values.shape != track.time_s.shape:
        raise ValueError("表面距离须逐点对应轨迹")
    ax.axhline(0., color="#43627a", lw=1)
    for part in segments(track, max_gap_s):
        line, = ax.plot(track.time_s[part]*1e9, values[part], ".-", color="#00887d", ms=3, picker=4)
        line.set_gid(str(track.particle_id))
    for label, t in events:
        ax.axvline(real64(t)*1e9, color="#bf4136", ls="--", label=label)
    ax.set(xlabel="Experiment time (ns)", ylabel="Clearance (µm)", title=f"ID {track.particle_id}   /   sampled distance")


def stop_table(ax, pairs, *, methods, ids=None):
    """Pick a cell by its gid. A dash means no comparable observed stops."""
    pairs = tuple(pairs)
    visible = None if ids is None else set(ids)
    selected = [p for p in pairs if visible is None or p.particle_id in visible]
    if not selected or visible is not None and len(selected) != len(visible):
        raise ValueError("显示范围须对应母群内的粒子")

    def label(end):
        event = end.boundary
        if not event:
            return end.reason.value
        return end.reason.value + " " + ("/".join(event.target) if event.target else event.basis.value)

    ax.set_axis_off()
    rows = [[str(p.particle_id), label(p.left), label(p.right),
             "—" if p.distance_m is None else f"{p.distance_m*1e6:.3f}"] for p in selected]
    ax.set_title(f"Recorded stops   /   {len(rows)} of {len(pairs)} particles")
    table = ax.table(cellText=rows, colLabels=["ID", *methods, "Δr (µm)"], loc="center",
                     colWidths=[.12, .36, .36, .16], cellLoc="center")
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#203f57" if not r else "#e8eff4" if r%2 else "#f5f8fa")
        if not r:
            cell.get_text().set_color("white")
        else:
            cell.set_gid(str(selected[r-1].particle_id))
            cell.set_picker(True)
    return table
