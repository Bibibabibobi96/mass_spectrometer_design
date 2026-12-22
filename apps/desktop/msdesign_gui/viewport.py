"""Drawing state is local to the view. CAD checks always use the installed solids."""
import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkCommonDataModel import vtkPlane

from msdesign.adapters.cadquery.exchange import surface_meshes
from msdesign.adapters.cadquery.step import placed_solids
from msdesign.components.electron_emitter.geometry import HelicalFilament
from msdesign.components.multipole import Multipole, AlongPath
from msdesign.components.stripe_corrector.corrector import StripeCorrector
from msdesign.geometry.curves import Path, polyline_m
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


def design_line(part):
    if isinstance(part, Multipole):
        if isinstance(part.route, AlongPath):
            return part.route.line.polyline_m(deflection_m=.000025)
        return [part.section(t)[0].translation_m for t in (part.start_m, part.stop_m)]
    if isinstance(part, StripeCorrector):
        return np.pad(polyline_m(part.outline, deflection_m=.000025), ((0, 0), (1, 0)))
    if isinstance(part, HelicalFilament):
        return polyline_m(Path((part.path,)), deflection_m=.000002)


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
        self.curves, self.labels = {}, None
        self.clip = vtkPlane()
        self.clipped = False
        self.ready = False

    def pick(self, actor):
        for key, a in self.actors.items():
            if a is actor:
                self.picked.emit(key)
                break

    def reset(self):
        self.ready = False
        self.references_clear()
        for actor in (*self.actors.values(), *self.outlines.values()):
            self.view.remove_actor(actor, render=False)
        self.actors.clear()
        self.outlines.clear()
        self.cache.clear()
        self.solids.clear()
        self.colors.clear()
        self.meshes.clear()
        self.view.render()

    def references_clear(self):
        for actor in (*self.frames, *self.curves.values()):
            self.view.remove_actor(actor, render=False)
        self.curves.clear()
        self.frames.clear()
        if self.labels is not None:
            self.view.remove_actor(self.labels, render=False)
            self.labels = None

    def install(self, assembly, result, fit):
        for k in list(self.actors):
            if k not in result or self.cache.get(k) is not result[k]:
                self.view.remove_actor(self.actors.pop(k), render=False)
                self.view.remove_actor(self.outlines.pop(k), render=False)
                self.meshes.pop(k)
        self.references_clear()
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
        for path, (part, pose) in assembly.instances.items():
            points = design_line(part)
            if points is not None:
                # Broken line segments distinguish the design reference from physical metal.
                xyz = pose.position(points)
                distance = np.r_[0., np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
                step = distance[-1] / 48
                marks = np.unique(np.r_[distance, np.arange(96) * step / 2])
                spans = np.column_stack((marks[:-1], marks[1:]))
                visible = spans[spans.mean(axis=1) % step < step * .5].ravel()
                line = pv.line_segments_from_points(np.column_stack([np.interp(visible, distance, a) for a in xyz.T]))
                self.curves[path] = self.view.add_mesh(line, color="#e54b69", line_width=3,
                                                       render=False, reset_camera=False, pickable=False)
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

    def layers(self, hidden, show_curves, show_names, show_grids):
        for path, actor in self.curves.items():
            actor.visibility = show_curves and any(k[0] == path and k not in hidden for k in self.actors)
        keys = [k for k in self.actors if k not in hidden and (show_grids or k in self.solids)]
        if self.labels is not None:
            self.view.remove_actor(self.labels, render=False)
            self.labels = None
        if show_names and keys:
            self.labels = self.view.add_point_labels(np.array([self.meshes[k].center for k in keys]),
                [physical_name(k) for k in keys], font_size=12, text_color="#162f43", shape_color="white",
                show_points=False, always_visible=True, render=False, reset_camera=False, name="Body names")

    def set_cut(self, plane=None):
        self.clipped = plane is not None
        if self.clipped:
            origin, normal = plane
            self.clip.SetOrigin(*origin)
            self.clip.SetNormal(*normal)
        for a in (*self.actors.values(), *self.outlines.values()):
            a.mapper.RemoveAllClippingPlanes()
            if self.clipped:
                a.mapper.AddClippingPlane(self.clip)
        self.view.render()

    def style(self, mode, groups, volts, limit, selected, hidden, opacity, wire, frames,
              feeds, conflicts, grids=True):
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
            a.visibility = k not in hidden and (grids or k in self.solids)
            a.prop.color = color
            a.prop.style = "wireframe" if wire else "surface"
            a.prop.show_edges = mode == "Potential" and group is not None and group not in volts
            a.prop.opacity = min(opacity, .42 if k not in self.solids else 1.)
            self.outlines[k].visibility = a.visibility and (k in selected or k in conflicts)
            self.outlines[k].prop.color = "#da3025" if k in conflicts else "#db8123"
        for a in self.frames:
            a.visibility = frames or not self.actors
        self.view.render()

    def section(self, axis, offset_mm, plot, pose=None):
        normal = np.eye(3)[axis] if pose is None else pose.rotation[:, 2]
        origin = normal*(offset_mm/1000.) if pose is None else pose.translation_m
        other = [i for i in range(3) if i != axis]
        for k, mesh in self.meshes.items():
            if not self.actors[k].visibility:
                continue
            cut = mesh.slice(normal=normal, origin=origin)
            if cut.n_cells:
                from matplotlib.collections import LineCollection
                plot.add_collection(LineCollection([(cell.points[:, other] if pose is None else
                                      pose.local_position(cell.points)[:, :2])*1000 for cell in cut.cell],
                                                    colors=pv.Color(self.colors[k]).hex_rgb))
        plot.autoscale_view()
        x, y, z = ("U", "V", "Station") if pose is not None else (
            "XYZ"[other[0]], "XYZ"[other[1]], "XYZ"[axis])
        plot.set(xlabel=x+" (mm)", ylabel=y+" (mm)", title=f"Display mesh   /   {z} = {offset_mm:g} mm")
        plot.set_aspect("equal", adjustable="datalim")
