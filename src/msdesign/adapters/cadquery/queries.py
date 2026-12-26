"""Spatial checks on existing placed CAD shapes. API lengths in metres."""
import numpy as np

from ...geometry.placement import unit_vector, xyz
from ...geometry.solids import SolidMeasure
from ...physics.quantities import real64, vector


def bounds_m(shape):
    """Measure the solid independently of any triangulation cached by STL export."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    return np.array(box.Get()).reshape(2, 3)*1e-3


def measure_solid(shape):
    """Use only known surface types to certify that edges carry all coordinate extrema."""
    faces = shape.Faces()
    if not faces or len(shape.Solids()) != 1:
        raise ValueError("Part reference requires one solid")
    ruled = all(face.geomType() in {"PLANE", "CYLINDER", "CONE", "EXTRUSION"} for face in faces)
    return SolidMeasure(bounds_m(shape), shape.Volume(tol=1e-8)*1e-9, ruled)


def _mm(point):
    return np.multiply(vector(point, 3), 1000.)


def _tolerance(tolerance_m):
    tol = real64(tolerance_m)
    if tol < 0:
        raise ValueError("Spatial tolerance must be nonnegative")
    return tol*1000


def contains(shape, point_m, *, tolerance_m=1e-9):
    """Match the strict interior convention of Body.contains, excluding faces."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_UNKNOWN

    classifier = BRepClass3d_SolidClassifier(shape.wrapped)
    tol = _tolerance(tolerance_m)

    def test(point):
        classifier.Perform(gp_Pnt(*(point*1000.)), tol)
        state = classifier.State()
        if state == TopAbs_UNKNOWN:
            raise ValueError("CAD point membership unresolved")
        return state == TopAbs_IN

    points = xyz(point_m)
    if points.ndim == 1:
        return test(points)
    lo, hi = bounds_m(shape)
    candidates = np.all((lo <= points) & (points <= hi), axis=-1)
    result = np.zeros(candidates.shape, dtype=bool)
    result[candidates] = np.fromiter(map(test, points[candidates]), dtype=bool)
    return result


def section(shape, point_m, normal):
    """Return all cut faces, including inner wires. Coordinates on CAD objects are mm."""
    from cadquery import Face

    plane = Face.makePlane(basePnt=tuple(_mm(point_m)), dir=unit_vector(normal))
    return tuple(shape.intersect(plane).Faces())


def face_at(shape, point_m, *, tolerance_m=1e-9):
    """Resolve a declared surface witness. Edges and missing witnesses are errors."""
    from cadquery import Vertex

    point = Vertex.makeVertex(*_mm(point_m))
    tol = _tolerance(tolerance_m)
    faces = [f for f in shape.Faces() if f.distance(point) <= tol]
    if len(faces) != 1:
        raise ValueError("Surface probe must identify one face")
    return faces[0]
