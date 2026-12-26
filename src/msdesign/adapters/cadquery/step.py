"""Build placed conductors for STEP exchange or an explicitly requested mesh."""

from ...geometry.electrodes import BodySet, members
from ...physics.quantities import real64
from .solids import build_bodies
from .exchange import read_step, write_step, write_meshes


def placed_solids(geometry, *, sources=None):
    bodies = ({(name, b.name): b for name, b in geometry.members} if type(geometry) is BodySet else
              {(name, e.body.name): e.body for name, e in members(geometry)})
    solids = build_bodies(bodies, sources=sources)
    for key, shape in solids.items():
        if not shape.isValid() or len(shape.Solids()) != 1:
            raise ValueError(f"Invalid or multi-solid electrode {key}")
    return solids


def geometry_relations(solids, *, distance_m=1e-8, volume_m3=1e-15, cross_instance_only=True):
    """Measure penetrating volume, zero-gap contact and minimum positive gap."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    distance_m, volume_m3 = real64(distance_m), real64(volume_m3)
    if min(distance_m, volume_m3) < 0:
        raise ValueError("Contact and intersection tolerances must be nonnegative")
    penetrations, contacts, minimum = {}, [], None
    entries = []
    for name, solid in solids.items():
        box = Bnd_Box()
        BRepBndLib.Add_s(solid.wrapped, box, False)
        entries.append((name, solid, box))
    for i, (left_name, left, a) in enumerate(entries):
        for right_name, right, b in entries[i+1:]:
            if cross_instance_only and left_name[0] == right_name[0]:
                continue
            # Unmeshed enclosing boxes bound the gap from below. Never infer contact from them.
            if minimum and a.Distance(b)*1e-3 > minimum[0]:
                continue
            pair = (left_name, right_name)
            gap = left.distance(right)*1e-3
            if gap <= distance_m:
                overlap = left.intersect(right).Volume()*1e-9
                if overlap > volume_m3:
                    penetrations[pair] = overlap
                else:
                    contacts.append(pair)
            elif minimum is None or gap < minimum[0]:
                minimum = (gap, pair)
    return penetrations, contacts, minimum


def checked_solids(geometry, *, sources=None):
    """Build the selected solids once, checking even pairs in the same instance."""
    solids = placed_solids(geometry, sources=sources)
    overlaps, _, _ = geometry_relations(solids, cross_instance_only=False)
    if overlaps:
        raise ValueError(f"Intersecting solids: {next(iter(overlaps))}")
    return solids


def export_step(geometry, path, *, mode="assembly", sources=None):
    solids = checked_solids(geometry, sources=sources)
    return write_step(path, geometry.name, solids, geometry.groups, mode=mode)


def export_stl(geometry, directory, *, deflection_m, angle_rad, sources=None):
    solids = checked_solids(geometry, sources=sources)
    return write_meshes(directory, geometry, solids,
                               deflection_m=deflection_m, angle_rad=angle_rad)


def cold_read(path, geometry, *, sources=None, atol_m=1e-8, atol_m3=1e-12):
    solids = placed_solids(geometry, sources=sources)
    return read_step(path, geometry.name, solids, geometry.groups, atol_m=atol_m, atol_m3=atol_m3)
