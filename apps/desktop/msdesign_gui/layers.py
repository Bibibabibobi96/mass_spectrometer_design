"""Optional, independently visible study layers in the existing experiment frame."""

import numpy as np
import pyvista as pv
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from vtkmodules.vtkRenderingCore import vtkCellPicker

from msdesign.application import diagnostics
from msdesign.geometry.extent import Extent
from msdesign.visualization import scene, style
from msdesign.visualization.selection import ParticleRows
from .editors import button


_FIELDS = {"electric_v_m": ("Electric", "V/m"), "magnetic_t": ("Magnetic", "T"),
           "force_field_v_m": ("Force expression", "V/m"), "potential_v": ("Potential", "V")}


class Layers(C.QObject):
    picked = C.Signal(object)

    def __init__(self, viewport):
        super().__init__(viewport)
        self.viewport, self.view = viewport, viewport.view
        self.controls = W.QWidget()
        layout = W.QVBoxLayout(self.controls)
        layout.setContentsMargins(4, 4, 4, 4)
        self.label, self.detail = W.QLabel("No study layers"), W.QLabel()
        self.detail.setTextFormat(C.Qt.PlainText)
        self.detail.setWordWrap(True)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.field, self.instant = W.QComboBox(), W.QComboBox()
        options = W.QHBoxLayout()
        layout.addLayout(options)
        for box in (self.field, self.instant):
            options.addWidget(box)
            box.currentIndexChanged.connect(self._probes)
        self.list = W.QListWidget()
        self.list.itemChanged.connect(self._toggle)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.detail)
        buttons = W.QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addWidget(button("Fit all visible", lambda: self.view.reset_camera()))
        buttons.addWidget(button("Clear particle", lambda: self._pick(None)))
        self.actors, self.rows, self.highlights = {}, {}, []
        self.visible, self.ranges = {}, {}
        self.clear()
        self.view.interactor.installEventFilter(self)

    def clear(self):
        for actor in (*self.actors.values(), *self.highlights):
            self.view.remove_actor(actor, render=False)
        self.actors.clear()
        self.rows.clear()
        self.visible.clear()
        self.ranges.clear()
        self.highlights.clear()
        self.list.clear()
        self.result = self.selection = self.reading = None
        for box in (self.field, self.instant):
            box.clear()
            box.hide()
        self.label.setText("No study layers")
        self.detail.clear()
        self.view.render()

    def preview(self, study):
        self._show(diagnostics.preview(study), study, "Source preview", True)

    def set_result(self, result, study, label):
        self._show(result, study, label, False)

    def _show(self, result, study, label, preview):
        self.clear()
        self.result, self.is_preview = result, preview
        self.label.setText(label)
        try:
            box = Extent(*study.bounds_m)
            self.length = np.linalg.norm(np.subtract(box.high_m, box.low_m))*.06
            self._context(study, box)
            self._particles(label)
            with C.QSignalBlocker(self.field), C.QSignalBlocker(self.instant):
                for key, (name, unit) in _FIELDS.items():
                    if result.get(key) is not None:
                        self.field.addItem(f"{name} · {unit}", key)
                for time in result.get("field_time_s", ()):
                    self.instant.addItem(f"{time:.7g} s")
            self.field.setVisible(self.field.count() > 0)
            self.instant.setVisible(self.instant.count() > 0)
            self._probes()
        except Exception:
            self.clear()
            raise

    def _add(self, key, mesh, color, *, show=False, caption=None, **options):
        if not mesh.n_points:
            return
        visible = self.visible.get(key, show)
        if "scalars" not in options and "scale" not in options:
            options["color"] = color
        actor = scene.add(self.view, mesh, label=key, lighting=False,
                          pickable=key in self.rows or key == "Probe sites", **options)
        actor.visibility = visible
        self.actors[key] = actor
        with C.QSignalBlocker(self.list):
            item = W.QListWidgetItem(caption or key)
            swatch = G.QPixmap(12, 12)
            swatch.fill(G.QColor(color))
            item.setIcon(G.QIcon(swatch))
            item.setData(C.Qt.UserRole, key)
            item.setCheckState(C.Qt.Checked if visible else C.Qt.Unchecked)
            item.setToolTip(item.text())
            self.list.addItem(item)

    def _toggle(self, item):
        key = item.data(C.Qt.UserRole)
        self.actors[key].visibility = self.visible[key] = item.checkState() == C.Qt.Checked
        self.select_particle(self.selection)

    def _context(self, study, box):
        native = study.backend != "reference"
        self._add("Requested domain" if native else "Display window", scene.region(box), "#687f9b",
                  show=self.is_preview and native, line_width=1.5)
        for owner, bounds, pitch in study.accuracy.get("refinements", ()):
            name = f"Requested refinement · {' / '.join(owner)} · {pitch:g} m"
            self._add(f"Region {len(self.actors)}", scene.region(Extent(*bounds)), "#9e679a",
                      caption=name, show=self.is_preview, line_width=2)
        if study.gas.kind != "vacuum":
            gas = study.gas
            axis = "xyz".index(gas.axis)
            edges = [box.low_m[axis], *(x for x in gas.knots_m if box.low_m[axis] < x < box.high_m[axis]),
                     box.high_m[axis]]
            sections = []
            for a, b in zip(edges, edges[1:]):
                lo, hi = list(box.low_m), list(box.high_m)
                lo[axis], hi[axis] = a, b
                sections.append(scene.region(Extent(lo, hi)))
            self._add("Gas", pv.merge(sections), "#119f96", line_width=2, show=self.is_preview,
                      caption=f"Gas window · {gas.species} · {gas.kind}")
        if plane := self.result.get("hit_plane"):
            disk = pv.Disc(center=plane["center_m"], normal=plane["normal"], inner=0.,
                           outer=plane["radius_m"], c_res=96)
            self._add("Observation plane", disk, "#36ab9c", opacity=style.OPACITY["plane"], show=True,
                      caption=f"Plane · {plane['name']} · direction {plane['direction']:+d}")

    def _particles(self, label):
        data = self.result
        for name, prefix, color in (("Births", "birth_", "#cc621b"), ("First directed hits", "hit_", "#009e73"),
                                    ("Plane crossings", "event_", "#6559c2"), ("Grid crossings", "grid_", "#207eae"),
                                    ("Gas collisions", "collision_", "#c15d91"),
                                    ("Tracks", "", style.TRACK)):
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
            mesh = scene.arrows(points[::stride], values[::stride], reference=reference, length_m=self.length)
            suffix = f" · every {stride}" if stride > 1 else ""
            self._add(name, mesh, "#cc7c18", show=show, caption=f"{name} · peak {reference:.4g} {unit}{suffix}")

    def _probes(self):
        if self.result is None:
            return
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
                if key not in self.ranges:
                    values = self.result[key]
                    magnitude = np.abs(values) if key == "potential_v" else np.linalg.norm(values, axis=-1)
                    self.ranges[key] = np.max(magnitude[np.isfinite(magnitude)], initial=0.)
                peak = self.ranges[key]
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
        self.view.reset_camera_clipping_range()
        self.view.render()

    def select_particle(self, pid):
        for actor in self.highlights:
            self.view.remove_actor(actor, render=False)
        self.highlights.clear()
        self.selection = pid
        self.detail.clear()
        if pid is not None:
            self.detail.setText(f"Particle {pid}")
            for key, rows in self.rows.items():
                selected = rows.particle_id == pid
                actor = self.actors[key]
                if actor.visibility and selected.any():
                    mesh = actor.mapper.dataset.extract_points(selected, adjacent_cells=False)
                    self.highlights.append(scene.add(self.view, mesh, label="Selected", color=style.SELECTED,
                                                      line_width=5, point_size=13, pickable=False))
        self.view.reset_camera_clipping_range()
        self.view.render()

    def _pick(self, pid):
        self.select_particle(pid)
        if self.result is not None and not self.is_preview:
            self.picked.emit(pid)

    def eventFilter(self, source, event):
        if (self.result is not None and event.type() == C.QEvent.MouseButtonRelease
                and event.button() == C.Qt.LeftButton and self.viewport.press is not None
                and (event.position()-self.viewport.press).manhattanLength() < 4):
            p, scale = event.position(), source.devicePixelRatioF()
            picker = vtkCellPicker()
            picker.SetTolerance(.002)
            picker.Pick(p.x()*scale, (source.height()-p.y())*scale-1, 0, self.view.renderer)
            actor, i = picker.GetActor(), picker.GetPointId()
            if i >= 0:
                key = next((k for k, a in self.actors.items() if a is actor), None)
                if key in self.rows:
                    pick = scene.pick_sample(actor.mapper.dataset, i, self.rows[key])
                    if key == "Grid crossings":
                        row = actor.mapper.dataset.point_data["row"][i]
                        name, sign = self.result["grid_name"][row], self.result["grid_direction"][row]
                        key = f"{name} · direction {sign:+d} · visit {pick.sample}"
                    self._pick(pick.particle_id)
                    self.detail.setText(f"Particle {pick.particle_id} · {key} · sample at {pick.time_s:.7g} s")
                elif key == "Probe sites" and self.reading is not None:
                    value = self.reading.status[i]
                    if self.reading.valid[i]:
                        value = f"{self.reading.values[i]} {_FIELDS[self.field.currentData()][1]}"
                    self.detail.setText(f"Probe {i+1} · {value}")
        return False
