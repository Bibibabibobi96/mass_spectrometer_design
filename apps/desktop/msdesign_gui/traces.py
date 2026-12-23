"""Diagram and time lanes derived from the same installed circuit as the editor."""
from math import degrees

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from msdesign.geometry.electrodes import physical_name as name

from .editors import scaled


def voltage(values, key):
    return f"{values[key]:.7g} V" if key in values else "—"


def table(headers):
    tree = W.QTreeWidget()
    tree.setHeaderLabels(headers)
    tree.setRootIsDecorated(False)
    tree.setAlternatingRowColors(True)
    tree.header().setSectionResizeMode(W.QHeaderView.ResizeToContents)
    tree.setTextElideMode(C.Qt.ElideMiddle)
    return tree


def phase_links(circuit, inputs):
    if not circuit.wiring:
        return ""
    return "    ·    ".join(f"{name(t.reference)} → {name(t.follower)}  {degrees(t.phase_rad):+.5g}°"
                            for t in circuit.wiring.locks if {t.reference, t.follower}.intersection(inputs))


class Rails(W.QWidget):
    """Connect all terminals to a centered group, without crossing other rows."""

    def __init__(self, count, reverse):
        super().__init__()
        self.count, self.reverse = count, reverse
        self.setFixedWidth(29)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(G.QPen(G.QColor("#709ec6"), 1.5))
        mid, end = self.height()//2, self.width()-1
        for i in range(self.count):
            lane = round((i+.5)*(self.height()+4)/self.count-2)
            a, b = (mid, lane) if self.reverse else (lane, mid)
            p.drawPolyline([C.QPoint(0, a), C.QPoint(13, a), C.QPoint(13, b), C.QPoint(end, b)])
            for dy in (-4, 4):
                p.drawLine(end-5, b+dy, end, b)


class Traces(W.QScrollArea):
    chosen = C.Signal(str, object)

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(W.QFrame.NoFrame)
        self.readings = []
        self.tiles = {}

    def populate(self, circuit, bodies, groups, scope, grids):
        self.readings.clear()
        self.tiles.clear()
        sheet = W.QWidget()
        grid = W.QGridLayout(sheet)
        grid.setContentsMargins(2, 4, 4, 4)
        grid.setHorizontalSpacing(0)
        grid.setVerticalSpacing(9)
        for col, label, stretch in ((0, "INPUTS  ·  GAIN", 4), (2, "GROUP", 3), (4, "MEMBERS", 4)):
            grid.setColumnStretch(col, stretch)
            caption = W.QLabel(label)
            caption.setObjectName("muted")
            grid.addWidget(caption, 0, col)
        if not groups:
            grid.addWidget(W.QLabel("No electrical connections in this selection."), 1, 0, 1, 5)

        def tile(kind, key, title, text, tip):
            node = W.QPushButton()
            node.setObjectName(kind)
            node.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
            node.setFixedHeight(47)
            node.setToolTip(tip)
            node.setCheckable(key is not None)
            node.setAccessibleName(tip)
            if key is not None:
                node.clicked.connect(lambda: self.chosen.emit(kind, key))
                self.tiles.setdefault((kind, key), []).append(node)
            if kind in ("input", "group"):
                self.readings.append((node, kind, key, title, text))
            else:
                node.setText(title + "\n" + text)
            return node

        def short(key):
            label = name(key).removeprefix(scope + "/") if scope else name(key)
            return sheet.fontMetrics().elidedText(label, C.Qt.ElideMiddle, max(110, (self.width()-114)//3))

        for i, g in enumerate(groups, 1):
            row = circuit.wiring.rows[g]
            left, right = W.QVBoxLayout(), W.QVBoxLayout()
            for box in (left, right):
                box.setSpacing(4)
                box.setAlignment(C.Qt.AlignVCenter)
            for k in circuit.feeds[g]:
                left.addWidget(tile("input", k, short(k), f"{row.gains[k]:+g} × ", name(k)))
            if row.offset_v or not row.gains:
                left.addWidget(tile("offset", None, "Offset" if row.gains else "Fixed",
                                    f"{row.offset_v:g} V", "Fixed potential contribution"))
            for k in sorted(circuit.members[g] & bodies):
                right.addWidget(tile("member", k, short(k), "Ideal grid" if k in grids else "Solid", name(k)))
            grid.addLayout(left, i, 0)
            for j, box in ((1, left), (3, right)):
                rail = Rails(box.count(), j == 3)
                grid.addWidget(rail, i, j)
                rail.setFixedHeight(box.count()*51-4)
            grid.addWidget(tile("group", g, short(g), "", circuit.wiring.describe(g)), i, 2, C.Qt.AlignVCenter)
            grid.addLayout(right, i, 4)
        grid.setRowStretch(len(groups)+1, 1)
        self.setWidget(sheet)
        self.verticalScrollBar().setValue(0)

    def highlight(self, kind, key, selected):
        for (role, k), nodes in self.tiles.items():
            for node in nodes:
                node.setChecked((role, k) == (kind, key) or (role == "member" and k in selected))

    def locate(self, kind, key):
        nodes = self.tiles.get((kind, key))
        if nodes:
            self.ensureWidgetVisible(nodes[0], 0, 40)

    def tick(self, inputs, volts):
        for node, kind, k, title, prefix in self.readings:
            node.setText(title + "\n" + prefix + voltage(inputs if kind == "input" else volts, k))


def samples(doc, circuit, groups, keys, lo, hi, mode):
    """Use public drives on both sides of each discontinuity, even in a partial design."""
    if hi <= lo:
        raise ValueError("Choose an increasing time window")
    if mode == "Difference" and len(groups) != 2:
        raise ValueError("Select two groups with Ctrl in the model tree")
    base = np.linspace(scaled(lo, 1e-6), scaled(hi, 1e-6), 1601)
    edges = np.unique([s for k in keys if k in doc.channels for s in doc.channels[k].breaks_s
                       if base[0] < s <= base[-1]])
    times = np.unique(np.concatenate([base, edges, np.nextafter(edges, -np.inf)]))
    signals = {}
    valid = set()
    for k in keys:
        values = None
        if k in doc.channels:
            try:
                values = np.broadcast_to(doc.channels[k].voltage_v(times), times.shape)
                valid.add(k)
            except ValueError:
                pass  # e.g. a sampled input whose defined interval does not cover this view
        if mode in ("All signals", "Supplies"):
            signals["input", k] = values
    if mode != "Supplies":
        active = [g for g in groups if valid.issuperset(circuit.feeds[g])]
        data = {}
        if active:
            subset = circuit.table.for_groups(active)
            values = [subset.voltages_v(t) for t in times]
            data = {g: np.array([v[g] for v in values]) for g in active}
        if mode == "Difference":
            a, b = groups
            if len(data) != 2:
                raise ValueError("Both groups need a defined voltage across this interval")
            signals["difference", (a, b)] = data[a] - data[b]
        else:
            signals.update({("group", g): data.get(g) for g in groups})
    return times*1e6, signals


class Lane(W.QWidget):
    seek = C.Signal(float)

    def __init__(self, times, values, color):
        super().__init__()
        self.color = G.QColor(color)
        self.setCursor(C.Qt.CrossCursor)
        self.setMinimumHeight(43)
        self.marker = -1
        self.path = G.QPainterPath()
        span = float(np.max(np.abs(values))) or 1.
        self.setToolTip(f"Vertical scale ±{span:.8g} V")
        x = (times-times[0])/(times[-1]-times[0])
        y = .5 - .43*values/span
        self.path.moveTo(x[0], y[0])
        for a, b in zip(x[1:], y[1:]):
            self.path.lineTo(a, b)
        self.lo, self.hi = times[0], times[-1]

    def mousePressEvent(self, event):
        self.seek.emit(self.lo + (self.hi-self.lo)*event.position().x()/max(1, self.width()))

    def mouseMoveEvent(self, event):
        if event.buttons() & C.Qt.LeftButton:
            self.mousePressEvent(event)

    def paintEvent(self, event):
        p = G.QPainter(self)
        w, h = self.width(), self.height()
        p.setPen(G.QColor(126, 158, 181, 85))
        p.drawLine(0, h//2, w, h//2)
        for i in range(5):
            p.drawLine(i*w//4, 0, i*w//4, h)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(G.QPen(self.color, 1.8))
        p.drawPath(G.QTransform.fromScale(w, h).map(self.path))
        p.setPen(G.QPen(G.QColor("#e79b37"), 2))
        if 0 <= self.marker <= 1:
            x = round(self.marker*(w-1))
            p.drawLine(x, 0, x, h)
