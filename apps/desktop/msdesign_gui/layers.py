"""Optional, independently visible study layers in the existing experiment frame."""

import json

import numpy as np
import pyvista as pv
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from vtkmodules.vtkRenderingCore import vtkCellPicker

from msdesign.application import diagnostics
from msdesign.assemblies.assembly import as_assembly
from msdesign.geometry.electrodes import physical_name
from msdesign.geometry.extent import Extent
from msdesign.geometry.placement import Placement
from msdesign.visualization import scene, style
from msdesign.visualization.selection import ParticleRows
from .editors import button
from .viewport import aperture_surface


_FIELDS = {"electric_v_m": ("Electric", "V/m"), "magnetic_t": ("Magnetic", "T"),
           "force_field_v_m": ("Force expression", "V/m"), "potential_v": ("Potential", "V")}


def _swatch(color):
    pixel = G.QPixmap(12, 12)
    pixel.fill(G.QColor(color))
    return G.QIcon(pixel)


class Layers(C.QObject):
    picked = C.Signal(object)

    def __init__(self, viewport, design=lambda: None):
        super().__init__(viewport)
        self.design = design
        self.viewport, self.view = viewport, viewport.view
        self.controls = W.QWidget()
        layout = W.QVBoxLayout(self.controls)
        layout.setContentsMargins(4, 4, 4, 4)
        self.sources = W.QListWidget()
        self.sources.setMaximumHeight(self.sources.fontMetrics().height()*5)
        self.sources.currentRowChanged.connect(self._activate)
        self.sources.itemChanged.connect(self._toggle)
        self.pages = W.QStackedWidget()
        self.remove = button("Remove", self._remove)
        self.lock = W.QCheckBox("Shared field scale")
        self.lock.setChecked(True)
        self.lock.toggled.connect(lambda: self._scale())
        self.detail = W.QLabel()
        self.detail.setTextFormat(C.Qt.PlainText)
        self.detail.setWordWrap(True)
        self.tools = [button("Context", lambda: self.view.reset_camera()), button("Source detail", self.focus_source)]
        layout.addWidget(self.sources)
        options = W.QHBoxLayout()
        layout.addLayout(options)
        options.addWidget(self.lock)
        options.addWidget(self.remove)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.detail)
        layout.addWidget(button("Clear particle", lambda: self._pick(None)))
        self.groups = []
        self.clear()
        self.view.interactor.installEventFilter(self)

    @property
    def actors(self):
        return self.groups[0].actors if self.groups else {}

    def clear(self):
        for group in self.groups:
            group.release()
        self.groups.clear()
        self.sources.clear()
        self.model = None
        self._activate(-1)
        self.detail.setText("No study layers")
        self.view.render()

    def preview(self, study):
        self.clear()
        self._add(None, study, "Input preview", preview=True)

    def set_result(self, result, study, label, *, model=...):
        self.clear()
        if model is not ...:
            self.model = json.dumps(model, sort_keys=True)
        self._add(result, study, label)

    def overlay(self, result, study, label, *, model):
        """Only job snapshots of the same lab design can share this viewport."""
        if not self.groups or self.model != json.dumps(model, sort_keys=True):
            self.detail.setText("Overlay needs an open result with the same model.")
            return False
        for i, group in enumerate(self.groups):
            if label == group.label:
                self.sources.setCurrentRow(i)
                return False
        self._add(result, study, label)
        return True

    def _add(self, result, study, label, preview=False):
        study = study.resolved(self.design())
        if preview:
            result = diagnostics.preview(study)
        used = {g.color for g in self.groups}
        color = next((c for c in style.PALETTE if c not in used), style.TRACK)
        group = _Trial(self, result, label, color, preview)
        try:
            group.populate(study)
            self.groups.append(group)
            primary = self.groups[0]
            if primary.selection is not None and result.get("birth_digest") == primary.result.get("birth_digest"):
                group.highlight(primary.selection)
            self._scale(None if self.lock.isChecked() else group)
        except Exception:
            if group in self.groups:
                self.groups.remove(group)
            group.release()
            raise
        self.pages.addWidget(group)
        with C.QSignalBlocker(self.sources):
            item = W.QListWidgetItem(_swatch(color), ("Overlay · " if len(self.groups) > 1 else "") + label)
            item.setCheckState(C.Qt.Checked)
            item.setToolTip(item.text())
            self.sources.addItem(item)
        self.sources.setCurrentRow(len(self.groups)-1)

    def focus_source(self):
        """Change the camera only. Birth rows are the ones already rendered."""
        index = self.sources.currentRow()
        points = self.groups[index].result.get("birth_position_m") if index >= 0 else None
        if points is None or not len(points):
            self.detail.setText("Select a preview or job with particle births first.")
            return
        center = (np.min(points, axis=0) + np.max(points, axis=0)) / 2
        radius = max(np.ptp(points, axis=0).max() * .65, self.groups[index].length * .025)
        self.view.reset_camera(bounds=np.column_stack((center-radius, center+radius)).ravel().tolist())
        self.detail.setText(f"Source detail · {len(points)} births · half width {radius:.4g} m")

    def _activate(self, index):
        self.remove.setEnabled(index > 0)
        self.lock.setEnabled(len(self.groups) > 1)
        self.pages.setCurrentIndex(index)
        self.detail.clear()

    def _toggle(self, item):
        group = self.groups[self.sources.row(item)]
        group.visible = item.checkState() == C.Qt.Checked
        group.refresh()

    def _remove(self):
        index = self.sources.currentRow()
        if index > 0:
            self.groups.pop(index).release()
            self.sources.takeItem(index)
            self._activate(self.sources.currentRow())
            self._scale()

    def _scale(self, selected=None):
        for group in self.groups if selected is None else (selected,):
            group.probes()
        self.detail.clear()
        self.view.reset_camera_clipping_range()
        self.view.render()

    def select_particle(self, pid, origin=None):
        self.detail.clear()
        if self.groups and (origin is not None or not self.groups[0].is_preview or pid is None):
            origin = origin or self.groups[0]
            digest = origin.result.get("birth_digest")
            if pid is not None:
                self.detail.setText(f"{origin.label} · Particle {pid}")
            for group in self.groups:
                linked = group is origin or (digest and digest == group.result.get("birth_digest"))
                group.highlight(pid if linked else None)
            self.view.render()

    def _pick(self, pid, origin=None):
        self.select_particle(pid, origin)
        if self.groups and not self.groups[0].is_preview:
            self.picked.emit(self.groups[0].selection)

    def eventFilter(self, source, event):
        if (self.groups and event.type() == C.QEvent.MouseButtonRelease
                and event.button() == C.Qt.LeftButton and self.viewport.press is not None
                and (event.position()-self.viewport.press).manhattanLength() < 4):
            p, scale = event.position(), source.devicePixelRatioF()
            picker = vtkCellPicker()
            picker.SetTolerance(.002)
            picker.Pick(p.x()*scale, (source.height()-p.y())*scale-1, 0, self.view.renderer)
            actor, i = picker.GetActor(), picker.GetPointId()
            if i >= 0:
                for j, group in enumerate(self.groups):
                    key = next((k for k, a in group.actors.items() if a is actor), None)
                    if key:
                        self.sources.setCurrentRow(j)
                        self.detail.setText(f"{group.label} · {group.pick(key, i)}")
                        break
        return False


class _Trial(W.QWidget):
    """Independently selectable layers and field time for one retained run."""

    def __init__(self, layers, result, label, color, preview):
        super().__init__(layers.pages)
        self.layers, self.view = layers, layers.view
        self.result, self.label, self.color, self.is_preview = result, label, color, preview
        self.visible, self.selection, self.reading = True, None, None
        self.actors, self.rows, self.highlights, self.ranges = {}, {}, [], {}
        self.checked = {}
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scope = W.QLabel()
        self.scope.setWordWrap(True)
        self.scope.setTextFormat(C.Qt.PlainText)
        layout.addWidget(self.scope)
        self.field, self.instant = W.QComboBox(), W.QComboBox()
        options = W.QHBoxLayout()
        layout.addLayout(options)
        for box in (self.field, self.instant):
            box.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(6)
            options.addWidget(box)
            box.currentIndexChanged.connect(lambda: layers._scale(self))
        self.list = W.QListWidget()
        self.list.itemChanged.connect(self._toggle)
        layout.addWidget(self.list, 1)

    def release(self):
        for actor in (*self.actors.values(), *self.highlights):
            self.view.remove_actor(actor, render=False)
        self.layers.pages.removeWidget(self)
        self.deleteLater()

    def populate(self, study):
        box = Extent(*study.bounds_m)
        self.length = np.linalg.norm(np.subtract(box.high_m, box.low_m))*.06
        scope = f"Lab xyz · m · {study.backend} · {study.action}"
        if len(times := self.result.get("time_s", ())):
            scope += f" · tracks {np.min(times):.6g} to {np.max(times):.6g} s"
        if model := self.result.get("field_model"):
            scope += f"\n{model}"
        self.scope.setText(scope)
        self._context(study, box)
        self._particles(self.label)
        with C.QSignalBlocker(self.field), C.QSignalBlocker(self.instant):
            for key, (name, unit) in _FIELDS.items():
                if self.result.get(key) is not None:
                    self.field.addItem(f"{name} · {unit}", key)
            for time in self.result.get("field_time_s", ()):
                self.instant.addItem(f"{time:.7g} s")
        self.field.setVisible(self.field.count() > 0)
        self.instant.setVisible(self.instant.count() > 0)

    def _add(self, key, mesh, color, *, show=False, caption=None, **options):
        if not mesh.n_points:
            return
        visible = self.checked.setdefault(key, show)
        if "scalars" not in options and "scale" not in options:
            options["color"] = color
        actor = scene.add(self.view, mesh, label=key, lighting=False,
                          pickable=key in self.rows or key == "Probe sites", **options)
        actor.visibility = self.visible and visible
        self.actors[key] = actor
        with C.QSignalBlocker(self.list):
            item = W.QListWidgetItem(caption or key)
            item.setIcon(_swatch(color))
            item.setData(C.Qt.UserRole, key)
            item.setCheckState(C.Qt.Checked if visible else C.Qt.Unchecked)
            item.setToolTip(item.text())
            self.list.addItem(item)

    def _toggle(self, item):
        key = item.data(C.Qt.UserRole)
        self.checked[key] = item.checkState() == C.Qt.Checked
        self.refresh()

    def refresh(self):
        for key, actor in self.actors.items():
            actor.visibility = self.visible and self.checked[key]
        self.highlight(self.selection)
        self.view.reset_camera_clipping_range()
        self.view.render()

    def _context(self, study, box):
        if (design := self.layers.design()) is not None:
            self._installed(as_assembly(design), study)
        if study.action == "voltages":
            return
        if study.action == "magnetostatic" and study.backend == "comsol":
            r, a, b = box.high_m[0], box.low_m[2], box.high_m[2]
            domain = pv.Cylinder(center=(0., 0., (b+a)/2), direction=(0., 0., 1.), radius=r, height=b-a)
            self._add("Requested air cylinder", domain, "#687f9b", show=self.is_preview, opacity=.1)
        else:
            native = study.backend != "reference"
            self._add("Requested domain" if native else "Display window", scene.region(box), "#687f9b",
                      show=self.is_preview and native, line_width=1.5)
        for i, (owner, bounds, pitch) in enumerate(study.accuracy.get("refinements", ()), 1):
            name = f"Requested refinement · {' / '.join(owner)} · {pitch:g} m"
            self._add(f"Region {i}", scene.region(Extent(*bounds)), "#9e679a",
                      caption=name, show=self.is_preview, line_width=2)
        if study.gas.kind != "vacuum":
            self._gas(study.gas, box)
        for i, source in enumerate(study.magnet, 1):
            self._magnet(i, source)
        if plane := self.result.get("hit_plane"):
            disk = pv.Disc(center=plane["center_m"], normal=plane["normal"], inner=0.,
                           outer=plane["radius_m"], c_res=96)
            self._add("Observation plane", disk, "#36ab9c", opacity=style.OPACITY["plane"], show=True,
                      caption=f"Plane · {plane['name']} · direction {plane['direction']:+d}")

    def _installed(self, assembly, study):
        if study.action == "replay" and (capture := study.replay.capture):
            instance = capture["instance"]
            center, half = np.array(capture["center_m"]), np.array(capture["half_widths_m"])
            mesh = scene.region(Extent(center-half, center+half))
            mesh.points = assembly.instances[instance][1].position(mesh.points)
            self._add(f"Capture window · {instance}", mesh, "#b23a83", line_width=2, show=True)
        # The viewport owns installed ideal grids. Other design planes are
        # shared across trials and need not have been recorded in a run.
        if self.layers.groups:
            return
        grids = {g.plane.key for g in assembly.ideal_grids}
        for plane in assembly.layout("Instrument", electrodes=False, planes=True).planes:
            if plane.key in grids or (plane.radius_m is None and plane.half_widths_m is None):
                continue
            self._add("Design plane · "+physical_name(plane.key), aperture_surface(plane), "#2e8987",
                      opacity=style.OPACITY["plane"])

    def _gas(self, gas, box):
        # Layer order follows increasing n dot x, including reversed installations.
        axis = gas.axis
        n = np.eye(3)["xyz".index(axis)] if isinstance(axis, str) else np.asarray(axis)
        surface = pv.Box()
        surface.points = np.where(surface.points > 0, box.high_m, box.low_m)
        projection = surface.points @ n
        lo, hi = projection.min(), projection.max()
        knots = () if gas.kind == "uniform" else gas.knots_m
        edges = [lo, *(x for x in knots if lo < x < hi), hi]
        direction = axis if isinstance(axis, str) else "n = " + " ".join(f"{x:.4g}" for x in n)
        for i, (a, b) in enumerate(zip(edges, edges[1:]), 1):
            slab = surface
            if a > lo:
                slab = slab.clip(normal=n, origin=n*a, invert=False)
            if b < hi:
                slab = slab.clip(normal=n, origin=n*b, invert=True)
            pressure = gas.kind
            if gas.kind == "step":
                pressure = f"{gas.pressures_pa[np.searchsorted(knots, a, side='right')]:g} Pa"
            elif gas.kind == "uniform":
                pressure = f"{gas.pressure_pa:g} Pa"
            name = f"Gas window · {gas.species} · {pressure} · {direction} · {a:g} to {b:g} m"
            self._add(f"Gas {i}", slab.extract_feature_edges(), "#119f96" if i % 2 else "#26849e",
                      line_width=2, show=self.is_preview, caption=name)
        if "flow_m_s" in self.result:
            self._vectors("Gas flow", self.result["points_m"], self.result["flow_m_s"], "m/s", False)

    def _magnet(self, i, source):
        kind = source["kind"]
        pose = Placement(source.get("rotation", np.eye(3)), source.get("translation_m", (0., 0., 0.)))
        name = f"Magnetic source {i} · {kind}"
        if kind == "coil":
            angle = np.linspace(0., 2*np.pi, 129)
            mesh = scene.reference_mesh(source["radius_m"]*np.c_[np.cos(angle), np.sin(angle), angle*0])
        elif kind == "wire":
            half = source["length_m"]/2
            mesh = scene.reference_mesh(((0., 0., -half), (0., 0., half)))
        elif kind == "sphere":
            mesh = pv.Sphere(radius=source["radius_m"])
            name += f" · {source['magnetization_a_m']:g} A/m"
        elif kind in ("winding", "permanent", "pole"):
            inner, outer = source["r_m"]
            a, b = source["z_m"]
            if inner:
                disk = pv.Disc(center=(0, 0, a), inner=inner, outer=outer, c_res=96)
                mesh = disk.extrude((0, 0, b-a), capping=True)
            else:
                mesh = pv.Cylinder(center=(0, 0, (a+b)/2), direction=(0, 0, 1), radius=outer, height=b-a)
            if kind == "permanent":
                name += f" · {source['remanence_t']:g} T"
            if kind != "winding":
                name += f" · μr {source['mu_r']:g}"
        else:
            # A uniform field has no physical source geometry. Do not open
            # external field files just to show a retained result.
            if kind == "uniform":
                name += f" · {pose.vector(source['magnetic_t'])} T"
            self.scope.setText(self.scope.text()+"\n"+name)
            return
        if kind in ("coil", "winding"):
            name += f" · {source.get('turns', 1)} turns"
        if "current_a" in source:
            name += f" · {source['current_a']:g} A"
        color = {"permanent": "#bc4952", "pole": "#586c87", "sphere": "#bc4952"}.get(kind, "#ac6f30")
        mesh.points = pose.position(mesh.points)
        self._add(f"Magnet {i}", mesh, color, caption=name, show=True, line_width=3,
                  opacity=1. if mesh.n_lines else style.OPACITY["interior"])

    def _particles(self, label):
        data = self.result
        for name, prefix, color in (("Births", "birth_", "#cc621b"), ("First directed hits", "hit_", "#009e73"),
                                    ("Plane crossings", "event_", "#6559c2"), ("Grid crossings", "grid_", "#207eae"),
                                    ("Gas collisions", "collision_", "#c15d91"),
                                    ("Tracks", "", self.color)):
            ids = data.get(prefix+"id" if prefix else "particle_id", ())
            if not len(ids):
                continue
            points, times = data[prefix+"position_m"], data[prefix+"time_s"]
            paths = () if prefix else tuple((int(i), int(j)) for i, j in data.get("track_paths", ()) if j-i > 1)
            rows = ParticleRows(label, data["birth_digest"], ids, points, times, paths=paths,
                                sample=data.get(prefix+"crossing"),
                                event=(name,) if prefix else None)
            self.rows[name] = rows
            self._add(name, scene.trajectory_mesh(rows), color, caption=f"{name} · {len(ids):,} samples",
                      show=prefix in ("", "birth_", "hit_"), line_width=2.5, point_size=8,
                      render_points_as_spheres=True)
            if prefix == "birth_":
                self._vectors("Emission velocity", points, data["birth_velocity_m_s"], "m/s", self.is_preview)

    def _vectors(self, name, points, values, unit, show, reference=None):
        if reference is None:
            reference = np.linalg.norm(values, axis=-1).max()
        if reference:
            stride = max(1, (len(points)+499)//500)
            field = name == "Field vectors"
            length = self.layers.groups[0].length if field and self.layers.lock.isChecked() else self.length
            mesh = scene.arrows(points[::stride], values[::stride], reference=reference, length_m=length)
            suffix = f" · every {stride}" if stride > 1 else ""
            self._add(name, mesh, self.color if field else "#cc7c18", show=show,
                      caption=f"{name} · {reference:.4g} {unit} at {length:.4g} m{suffix}")

    def _peak(self, key):
        if key not in self.ranges:
            values = self.result[key]
            magnitude = np.abs(values) if key == "potential_v" else np.linalg.norm(values, axis=-1)
            self.ranges[key] = np.max(magnitude[np.isfinite(magnitude)], initial=0.)
        return self.ranges[key]

    def probes(self):
        for i in reversed(range(self.list.count())):
            key = self.list.item(i).data(C.Qt.UserRole)
            if key in ("Probe sites", "Field vectors"):
                self.view.remove_actor(self.actors.pop(key), render=False)
                self.list.takeItem(i)
        self.reading = None
        points = np.asarray(self.result.get("points_m", ()))
        if len(points):
            caption = f"Probe sites · {len(points)}"
            key = self.field.currentData()
            color = {}
            if key:
                self.reading = diagnostics.samples(self.result, key, self.instant.currentIndex())
                caption += f" · {np.count_nonzero(self.reading.valid)} valid"
                groups = self.layers.groups if self.layers.lock.isChecked() else (self,)
                peak = max(g._peak(key) for g in groups if g.result.get(key) is not None)
                if key != "potential_v":
                    self._vectors("Field vectors", points, self.reading.values, _FIELDS[key][1], True, peak)
                elif peak:
                    color = dict(scale=style.Scale(key, (-peak, peak), "signed"))
                    caption += f" · ±{peak:.4g} V"
            mesh = scene.probe_mesh(points, readings=self.reading)
            if key and not color and not self.reading.valid.all():
                mesh["colors"] = np.where(self.reading.valid[:, None], (135, 81, 181), (149, 156, 163)).astype("u1")
                color = dict(scalars="colors", rgb=True)
            self._add("Probe sites", mesh, "#8751b5", caption=caption, show=True,
                      point_size=9, render_points_as_spheres=True, **color)

    def highlight(self, pid):
        for actor in self.highlights:
            self.view.remove_actor(actor, render=False)
        self.highlights.clear()
        self.selection = pid
        if pid is not None:
            for key, rows in self.rows.items():
                selected = rows.particle_id == pid
                actor = self.actors[key]
                if actor.visibility and selected.any():
                    mesh = actor.mapper.dataset.extract_points(selected, adjacent_cells=False)
                    self.highlights.append(scene.add(self.view, mesh, label="Selected", color=style.SELECTED,
                                                      line_width=5, point_size=13, pickable=False))

    def pick(self, key, i):
        mesh = self.actors[key].mapper.dataset
        if key in self.rows:
            pick = scene.pick_sample(mesh, i, self.rows[key])
            if key in ("Plane crossings", "Grid crossings"):
                row = mesh.point_data["row"][i]
                if key == "Grid crossings":
                    name, sign = self.result["grid_name"][row], self.result["grid_direction"][row]
                else:
                    name, sign = self.result["hit_plane"]["name"], self.result["event_direction"][row]
                key = f"{name} · direction {sign:+d} · visit {pick.sample}"
            self.layers._pick(pick.particle_id, self)
            return f"Particle {pick.particle_id} · {key} · vertex at {pick.time_s:.7g} s"
        site = f"Probe {i+1} · {mesh.points[i]} m"
        if self.reading is None:
            return site
        value = self.reading.status[i]
        if self.reading.valid[i]:
            value = f"{self.reading.values[i]} {_FIELDS[self.field.currentData()][1]}"
        return f"{site} · {self.instant.currentText()} · {value}"
