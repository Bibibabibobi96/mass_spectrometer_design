"""Display defaults shared by the two optional renderers. No global rc or theme edits."""

from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, real64, vector

PAPER = "#FFFFFF"
INK, TEXT, GRID = "#172B3A", "#536577", "#DFE5EB"
METAL, EDGE, PART = "#AAB5C0", "#455767", "#C2B8A8"
SELECTED, CONFLICT = "#B23A83", "#D55E00"
PALETTE = ("#0072B2", "#E69F00", "#009E73", CONFLICT, "#56B4E9", "#CC79A7", "#000000")
TRACK = PALETTE[0]
EVENT = {"birth": "o", "sample": ".", "forward": "^", "reverse": "v", "collision": "+",
         "contact": "D", "detector": "*", "stop": "x", "estimate": "s", "selected": "o"}
LINE = {"recorded": "-", "comparison": "--", "ideal": "-.", "guide": ":"}
REGION = {"requested": (0, (7, 3)), "computed": ":", "reliable": "--", "active": "-"}
MAP = {"magnitude": "viridis", "energy": "viridis", "density": "magma", "gas": "cividis",
       "temperature": "inferno", "signed": "RdBu_r", "phase": "twilight"}
ORDER = {name: n for n, name in enumerate(
    ("field", "material", "grid", "region", "vector", "edge", "track", "event", "selected"), 1)}
LENGTH = {"m": 1., "mm": 1e3, "µm": 1e6, "nm": 1e9}
TIME = {"s": 1., "ms": 1e3, "µs": 1e6, "ns": 1e9, "ps": 1e12}
WIDTH_MM = {"report": 160, "single": 89, "double": 183, "presentation": 300}
OPACITY = {"solid": 1., "interior": .28, "plane": .2, "gas": .15, "birth": .15,
           "refinement": .1, "selected": 1., "event": 1.}


def reference_points(xyz_m):
    """One uninterrupted reference line, with no particle or clock identity."""
    points = array64(xyz_m)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Specify at least two reference points in world XYZ")
    return points


@dataclass(frozen=True)
class Scale:
    """One named quantity, in the labelled units. Reuse explicitly across views or frames."""
    label: str
    limits: tuple[float, float]
    kind: str = "magnitude"

    def __post_init__(self):
        a, b = vector(self.limits, 2)
        if not self.label.strip() or self.kind not in MAP or not a < b:
            raise ValueError("A color scale needs a quantity, a known kind and increasing limits")
        if self.kind == "signed" and a != -b:
            raise ValueError("Use symmetric limits for zero-centered signed data")
        object.__setattr__(self, "limits", (a, b))

    @property
    def cmap(self):
        return MAP[self.kind]


def values(data):
    """Keep unknown samples masked when a renderer requires ordinary float arrays."""
    if np.ma.isMaskedArray(data):
        data = np.where(np.ma.getmaskarray(data), np.nan, data.data)
    return array64(data, allow_missing=True)


def figure(*, profile="report", aspect=1.6):
    """Create an independent Matplotlib figure. The caller owns layout, export and display."""
    from matplotlib.figure import Figure

    width = WIDTH_MM[profile] / 25.4
    return Figure(figsize=(width, width / real64(aspect)), facecolor=PAPER, layout="constrained")


def axes(ax, *, title, xlabel, ylabel):
    """Set up a panel once. Keep application-wide fonts and backend untouched."""
    ax.set_facecolor(PAPER)
    ax.set_title(title, fontsize=11, loc="left", color=INK, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
    ax.tick_params(labelsize=8, colors=TEXT, length=3)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
