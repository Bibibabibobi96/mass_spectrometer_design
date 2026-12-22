"""Translate SI shape definitions to OpenCASCADE solids in millimetres."""
import numpy as np

from ...geometry.curves import Arc, BSplineCurve, Helix, Line, Polynomial
from ...geometry.solids import (
    Boolean, Box, ConvexPolyhedron, Cylinder, EllipticCylinder, ExactSolid, Extrude, Frustum, Moved, Revolve, Sweep,
)


def _location(pose):
    import cadquery as cq
    from OCP.gp import gp_Trsf

    transform = gp_Trsf()
    transform.SetValues(*np.column_stack((pose.rotation, 1000*pose.translation_m)).flatten())
    return cq.Location(transform)


def _spline(control_points, curve):
    from OCP.Geom import Geom_BSplineCurve
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from OCP.gp import gp_Pnt

    poles = TColgp_Array1OfPnt(1, len(control_points))
    for i, point in enumerate(control_points, 1):
        poles.SetValue(i, gp_Pnt(*point))
    values, counts = np.unique(curve.knots, return_counts=True)
    knots = TColStd_Array1OfReal(1, len(values))
    mult = TColStd_Array1OfInteger(1, len(values))
    for i, (k, count) in enumerate(zip(values, counts, strict=True), 1):
        knots.SetValue(i, k)
        mult.SetValue(i, int(count))
    return Geom_BSplineCurve(poles, knots, mult, curve.degree, False)


def _wire(path, *, radial=False):
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge

    def mm(point):
        if len(point) == 3:
            return tuple(np.multiply(point, 1000.))
        x, y = point
        return (x*1000, 0., y*1000) if radial else (x*1000, y*1000, 0.)

    edges = []
    for curve in path.segments:
        if isinstance(curve, Polynomial):
            curve = curve.as_bspline()
        if isinstance(curve, Line):
            edges.append(cq.Edge.makeLine(mm(curve.start_m), mm(curve.end_m)))
        elif isinstance(curve, Arc):
            edges.append(cq.Edge.makeThreePointArc(*(mm(curve.position_m(t)) for t in (0., .5, 1.))))
        elif isinstance(curve, BSplineCurve):
            spline = _spline([mm(p) for p in curve.control_points_m], curve)
            edges.append(cq.Edge(BRepBuilderAPI_MakeEdge(spline).Edge()))
        elif isinstance(curve, Helix):
            pitch = 1000*curve.pitch_m
            helix = cq.Wire.makeHelix(pitch, pitch*curve.turns, 1000*curve.radius_m,
                                      lefthand=curve.handedness < 0)
            edges.extend(helix.Edges())
    return cq.Wire.assembleEdges(edges)


def source_members(path):
    """Preserve the exact identities and installed positions of a STEP assembly."""
    import cadquery as cq

    parts = {}
    for shape, label, loc, _ in cq.Assembly.importStep(str(path)):
        if label in parts:
            raise ValueError(f"Duplicate exact member {label}")
        parts[label] = shape.moved(loc)
    return parts


def build_bodies(bodies, *, sources=None):
    """External sources map (source ID, version) to verified STEP paths. Read only on use."""
    import cadquery as cq
    from functools import cache

    @cache
    def load(source_id, version):
        if not sources or (source_id, version) not in sources:
            raise ValueError(f"Missing exact source {source_id} {version}")
        return source_members(sources[source_id, version])

    def build(s):
        if isinstance(s, ConvexPolyhedron):
            points = np.multiply(s.vertices_m, 1000.)
            faces = []
            for triangle, plane in zip(s.triangles, s.planes, strict=True):
                a, b, c = points[list(triangle)]
                if np.cross(b-a, c-a) @ plane[:3] < 0:
                    b, c = c, b
                loop = cq.Wire.makePolygon([tuple(p) for p in (a, b, c)], close=True)
                faces.append(cq.Face.makeFromWires(loop))
            return cq.Solid.makeSolid(cq.Shell.makeShell(faces)).clean()
        if isinstance(s, Box):
            return cq.Solid.makeBox(1000*s.width_m, 1000*s.depth_m, 1000*s.length_m,
                                    (-500*s.width_m, -500*s.depth_m, 0))
        if isinstance(s, Cylinder):
            return cq.Solid.makeCylinder(1000*s.radius_m, 1000*s.length_m)
        if isinstance(s, Frustum):
            return cq.Solid.makeCone(1000*s.bottom_m, 1000*s.top_m, 1000*s.length_m)
        if isinstance(s, EllipticCylinder):
            return cq.Workplane("XY").ellipse(1000*s.x_radius_m, 1000*s.y_radius_m).extrude(1000*s.length_m).val()
        if isinstance(s, Moved):
            return build(s.shape).moved(_location(s.placement))
        if isinstance(s, Boolean):
            solid = build(s.base)
            for tool in s.tools:
                other = build(tool)
                if s.operation == "difference":
                    solid = solid.cut(other)
                elif s.operation == "union":
                    solid = solid.fuse(other)
                else:
                    solid = solid.intersect(other)
            return solid.clean()
        if isinstance(s, Extrude):
            return cq.Solid.extrudeLinear(_wire(s.profile), [], (0, 0, 1000*s.length_m))
        if isinstance(s, Revolve):
            return cq.Solid.revolve(_wire(s.profile, radial=True), [], 360., (0, 0, 0), (0, 0, 1))
        if isinstance(s, Sweep):
            path = _wire(s.path)
            section = cq.Wire.makeCircle(1000*s.radius_m, path.startPoint(), path.tangentAt(0))
            return cq.Solid.sweep(section, [], path, isFrenet=True)
        if isinstance(s, ExactSolid):
            parts = load(s.source_id, s.version)
            if s.member not in parts:
                raise ValueError(f"Source {s.source_id} {s.version} lacks member {s.member}")
            return parts[s.member]
        raise TypeError("Unsupported CAD shape")

    return {key: build(body.shape).moved(_location(body.placement)) for key, body in bodies.items()}
