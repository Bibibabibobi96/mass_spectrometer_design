"""Drawing state is local to the view. CAD checks always use the installed solids."""
import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
import pyvista as pv
from pyvistaqt import QtInteractor

from msdesign.adapters.cadquery.exchange import surface_meshes
from msdesign.adapters.cadquery.step import placed_solids
from msdesign.geometry.electrodes import BodySet, definition_signature, physical_name
from msdesign.visualization.scene.layers import add, surface


class Job(C.QObject):
    finished = C.Signal(object, object, object)

    def __init__(self, work, done):
        super().__init__()
        self.work, self.done = work, done

    def run(self):
        try:
            self.finished.emit(self, self.work(), None)
        except Exception as exc:
            self.finished.emit(self, None, str(exc))


def meshes(assembly, sources, previous=None):
    if not assembly.body_members:
        return {}
    geometry = assembly.solids("Instrument")
    cache = {} if sources else previous or {}
    signatures = {(s, b.name): definition_signature(b) for s, b in geometry.members}
    changed = [(s, b) for s, b in geometry.members if (s, b.name) not in cache
               or signatures[s, b.name] != cache[s, b.name][0]]
    result = dict(cache)
    if changed:
        solids = placed_solids(BodySet(geometry.name, tuple(changed)), sources=sources)
        for k, vertices, triangles in surface_meshes(solids, deflection_m=.000025, angle_rad=.16):
            result[k] = signatures[k], solids[k], vertices, triangles
    return {k: result[k] for k in signatures}


def grid_surface(grid):
    plane = grid.plane
    if plane.radius_m is not None:
        return pv.Disc(center=plane.center_m, outer=plane.radius_m, normal=plane.normal, c_res=100)
    a, b = plane.half_widths_m
    points = grid.placement.position([[-a, -b, 0.], [a, -b, 0.], [a, b, 0.], [-a, b, 0.]])
    return pv.PolyData(points, [4, 0, 1, 2, 3])


PALETTE = ("#308b9a", "#c18144", "#6477b2", "#a5566c", "#639875", "#9274ab", "#8d795f")


class Viewport(W.QWidget):
    picked = C.Signal(object)

    def __init__(self):
        super().__init__()
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.view = QtInteractor(self, auto_update=False)
        layout.addWidget(self.view.interactor)
        self.view.set_background("#dce6ee", top="#f8fafc")
        self.view.enable_parallel_projection()
        self.view.add_axes()
        self.view.enable_mesh_picking(callback=self.pick, left_clicking=True, use_actor=True,
                                      show=False, show_message=False)
        self.actors, self.meshes, self.solids = {}, {}, {}
        self.colors, self.frames, self.cache, self.outlines = {}, [], {}, {}
        self.ready = False

    def pick(self, actor):
        for key, a in self.actors.items():
            if a is actor:
                self.picked.emit(key)
                break

    def reset(self):
        self.ready = False
        for actor in (*self.actors.values(), *self.frames, *self.outlines.values()):
            self.view.remove_actor(actor, render=False)
        self.actors.clear()
        self.outlines.clear()
        self.cache.clear()
        self.frames.clear()
        self.solids.clear()
        self.colors.clear()
        self.meshes.clear()
        self.view.render()

    def install(self, assembly, result, fit):
        for k in list(self.actors):
            if k not in result or self.cache.get(k) is not result[k]:
                self.view.remove_actor(self.actors.pop(k), render=False)
                self.view.remove_actor(self.outlines.pop(k), render=False)
                self.meshes.pop(k)
        for a in self.frames:
            self.view.remove_actor(a, render=False)
        self.frames.clear()
        self.cache = result
        self.solids = {k: record[1] for k, record in result.items()}
        for k, (_, _, v, t) in result.items():
            if k not in self.meshes:
                self.meshes[k] = surface(k, v, t)
        for grid in assembly.ideal_grids:
            if grid.plane.key in self.meshes:
                raise ValueError(f"Duplicated surface identity {grid.plane.key}")
            self.meshes[grid.plane.key] = grid_surface(grid)
        for k, mesh in self.meshes.items():
            if k in self.actors:
                continue
            self.actors[k] = add(self.view, mesh, name=physical_name(k), label=physical_name(k),
                                 ambient=.31, diffuse=.68, specular=.2, specular_power=25)
            self.outlines[k] = self.view.add_mesh(mesh.outline(), color="#e08224", lighting=False,
                                                  line_width=2, render=False, reset_camera=False, pickable=False)
        length = max((mesh.length for mesh in self.meshes.values()), default=.01)*.18
        for _, pose in assembly.instances.values():
            for i, color in enumerate(("#c3574b", "#168468", "#346ace")):
                line = pv.Arrow(start=pose.translation_m, direction=pose.rotation[:, i], scale=length)
                self.frames.append(self.view.add_mesh(line, color=color, render=False, reset_camera=False,
                                                      pickable=False))
        self.ready = True
        if fit:
            self.fit()
        else:
            self.view.reset_camera_clipping_range()

    def fit(self):
        self.view.view_vector((1., -2.2, 1.5), viewup=(1., .55, .38))
        self.view.reset_camera()

    def style(self, mode, groups, volts, limit, selected, hidden, opacity, wire, frames,
              feeds, conflicts):
        colors = {}
        for k in (*self.solids, *(k for k in self.actors if k not in self.solids)):
            a = self.actors[k]
            group = groups.get(k)
            category = group if mode == "Group" else k[0]
            if mode == "Supply":
                category = feeds.get(group)
            color = colors.setdefault(category, PALETTE[len(colors) % len(PALETTE)])
            if mode == "Metal":
                color = "#91a5b4"
            if mode in ("Group", "Supply", "Potential") and group is None:
                color = "#8c999f"
            if mode == "Potential":
                color = "#8c999f"
                if group in volts:
                    value = volts[group]/limit
                    target = np.array([207, 72, 48] if value > 0 else [42, 105, 198])
                    color = tuple(int(v) for v in (232 + (target-232)*min(abs(value), 1.)))
            self.colors[k] = color
            a.visibility = k not in hidden
            a.prop.color = color
            a.prop.style = "wireframe" if wire else "surface"
            a.prop.opacity = min(opacity, .42 if k not in self.solids else 1.)
            self.outlines[k].visibility = a.visibility and (k in selected or k in conflicts)
            self.outlines[k].prop.color = "#da3025" if k in conflicts else "#db8123"
        for a in self.frames:
            a.visibility = frames or not self.actors
        self.view.render()

    def section(self, axis, offset_mm, plot):
        normal = np.eye(3)[axis]
        other = [i for i in range(3) if i != axis]
        for k, mesh in self.meshes.items():
            if not self.actors[k].visibility:
                continue
            cut = mesh.slice(normal=normal, origin=normal*(offset_mm/1000.))
            if cut.n_cells:
                from matplotlib.collections import LineCollection
                plot.add_collection(LineCollection([cell.points[:, other]*1000 for cell in cut.cell],
                                                    colors=pv.Color(self.colors[k]).hex_rgb))
        plot.autoscale_view()
        plot.set(xlabel="XYZ"[other[0]]+" (mm)", ylabel="XYZ"[other[1]]+" (mm)",
                 title=f"Display mesh   /   {'XYZ'[axis]} = {offset_mm:g} mm")
        plot.set_aspect("equal", adjustable="datalim")
