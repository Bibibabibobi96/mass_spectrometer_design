"""Use a dedicated table panel and already paired scientific endpoints."""

from .style import INK, PAPER


def stop_table(ax, pairs, *, methods, ids=None):
    """Pick a cell by its gid. A dash means no comparable observed stops."""
    pairs = tuple(pairs)
    visible = None if ids is None else set(ids)
    selected = [p for p in pairs if visible is None or p.particle_id in visible]
    if not selected or visible is not None and len(selected) != len(visible):
        raise ValueError("Select distinct IDs present in the population")

    def label(end):
        event = end.boundary
        if not event:
            return end.reason.value
        target = " " + "/".join(event.target) if event.target else ""
        return f"{end.reason.value}{target}\n{event.basis.value}"

    ax.set_axis_off()
    rows = [[str(p.particle_id), label(p.left), label(p.right),
             "—" if p.distance_m is None else f"{p.distance_m*1e6:.3f}"] for p in selected]
    ax.set_title(f"Recorded stops   /   {len(rows)} of {len(pairs)} particles")
    table = ax.table(cellText=rows, colLabels=["ID", *methods, "Δr (µm)"], loc="center",
                     colWidths=[.12, .36, .36, .16], cellLoc="center")
    table.scale(1., 1.8)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor(PAPER)
        cell.set_facecolor(INK if not r else "#e8eff4" if r%2 else "#f5f8fa")
        if not r:
            cell.get_text().set_color("white")
        else:
            cell.set_gid(str(selected[r-1].particle_id))
            cell.set_picker(True)
    return table
