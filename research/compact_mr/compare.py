"""Solve Laplace near the positive mirror turn and compare native crossings by ID."""

import numpy as np
from msdesign.fields.grid import harmonic_interior
from msdesign.store.codecs.tables import read_archived_columns
from msdesign.adapters.simion.inputs import potential_nodes
from msdesign.adapters.simion.regional import potential_block
from msdesign.analysis.motion.history import event_sequence
from msdesign.physics.quantities import integers64
from msdesign.geometry.shapes import ObservationPlane
from msdesign.store.codecs.observations import read_observations
from msdesign.store.codecs.parameters import read_parameters
from msdesign.geometry.placement import scale_points
from msdesign.physics.kinematics import electrostatic_scale
from msdesign.analysis.optics.focus import sample_focus


def oa_reference(base):
    """Remove the standalone OA offset and check installed entry and birth times."""
    from research.compact_mr.geometry import oa_placement
    oa = read_parameters(base/"run-0855/oa_focus.json")
    placement = oa_placement(oa)

    def by_id(file, *, surface=None):
        keys = ["particle_id", "time_s", "position_m", "velocity_m_s",
                "weight" if surface is None else "surface_id"]
        data = read_archived_columns(base/file, keys)
        data["particle_id"] = integers64(data["particle_id"])
        result = {}
        for record in zip(*(data[k] for k in keys), strict=True):
            row = dict(zip(keys, record, strict=True))
            if surface is not None and row["surface_id"] != surface:
                continue
            pid = row["particle_id"]
            if pid in result:
                raise ValueError("Expected one historical OA row per ID")
            result[pid] = row
        return result

    births = by_id("0189/initial_states.parquet")
    original = by_id("0870/initial_states.parquet")
    exits = by_id("0189/events.parquet", surface="oa_focus_exit")
    if not exits.keys() == original.keys() == births.keys() or oa["reference_particle_id"] not in births:
        raise ValueError("Missing OA birth, reference particle or exit record")
    z, t, v, weights = [], [], [], []
    for pid, row in births.items():
        event = exits[pid]
        start = original[pid]
        if row["time_s"] != start["time_s"] or row["weight"] != start["weight"]:
            raise ValueError("OA birth time or weight mismatch")
        np.testing.assert_allclose(placement.vector(row["velocity_m_s"]),start["velocity_m_s"],atol=1e-10,rtol=0)
        if pid==oa["reference_particle_id"]:
            displacement = np.subtract(event["position_m"],row["position_m"])
            measured = start["position_m"]+placement.vector(displacement)
            expected = oa["reference_state"]
            np.testing.assert_allclose(measured,np.array(expected["position_mm"])*.001,atol=1e-12,rtol=0)
            np.testing.assert_allclose(placement.vector(event["velocity_m_s"]),expected["velocity_m_s"],atol=1e-8,rtol=0)
        z.append(row["position_m"][2])
        t.append(event["time_s"]-row["time_s"])
        v.append(-event["velocity_m_s"][2])
        weights.append(row["weight"])
    slope, rms = sample_focus(z, t, v, weights=weights)
    return dict(tof_s=t, linear_focus_m=slope.distance_m, rms_focus_m=rms.distance_m)


def local_fields(base, scale):
    # Vacuum cube of side 12 mm around (0,0,280) mm with original PA boundary potentials.
    block, pitch = potential_block(base/"0876/1.pa",(364,292,0),12)
    result = []
    for stride in (4,2,1):
        h = pitch*stride*scale
        phi = block[::stride,::stride,::stride]
        potential = harmonic_interior(phi)
        mid = len(potential)//2
        ez = (potential[mid-1,mid,mid]-potential[mid+1,mid,mid])/(2*h)
        result.append(dict(pitch_m=h,ez_v_m=float(ez),center_v=float(potential[mid,mid,mid]),
                           max_difference_v=float(np.max(abs(potential-phi[1:-1,1:-1,1:-1])))))
    return result


def _observation_scope(obs, scale):
    """Scale observations consistently, independent of plane order."""
    planes = tuple(p.scaled(scale) for p in obs.planes)
    selected = None if obs.selected_plane is None else planes[obs.selected_plane]
    return frozenset(planes), frozenset(obs.directions), selected, obs.selected_direction, obs.selected_crossing


def compare(original, compact, *, scale=.6, voltage_ratio=1.):
    similarity = electrostatic_scale(scale, voltage_ratio)
    a,x = read_observations(original)
    b,y = read_observations(compact)
    rows = a.rows_for(b.particle_id, coverage="complete")
    if (a.description != b.description or a.species != b.species
            or any(x.ends[i].outcome != end.outcome
                   for i, end in zip(rows, y.ends, strict=True))):
        raise ValueError("Population, species, termination, status or boundary mismatch")
    np.testing.assert_allclose(scale_points(a.position_m[rows], factor=scale), b.position_m, rtol=0, atol=1e-15)
    if _observation_scope(x, scale) != _observation_scope(y, 1.):
        raise ValueError("Scaled plane, aperture or event selection mismatch")
    np.testing.assert_allclose(a.velocity_m_s[rows]*similarity.speed, b.velocity_m_s, rtol=1e-14, atol=0)
    for attr in ("weight","time_s"):
        np.testing.assert_array_equal(getattr(a,attr)[rows],getattr(b,attr))
    i, first = event_sequence(x)
    j, second = event_sequence(y)
    if first != second or not first:
        raise ValueError("Missing or reordered events")
    original_tof, compact_tof = x.tof_s()[i], y.tof_s()[j]
    if np.any(original_tof <= 0) or np.any(compact_tof <= 0):
        raise ValueError("Scaling requires positive flight times")
    ratios = compact_tof / original_tof
    return dict(events=len(i),max_ratio_error=float(np.max(abs(ratios-similarity.duration))),
                max_position_error_m=float(np.max(abs(y.position_m[j]/scale-x.position_m[i]))),
                max_velocity_error_m_s=float(np.max(abs(y.velocity_m_s[j]/similarity.speed-x.velocity_m_s[i]))))


def seam_planes(scale):
    """Shared z boundaries of the frozen local windows, in the experiment frame."""
    from .run import GRID

    return tuple(ObservationPlane.axial(f"seam_{i}", item[3][3]*.001, "mr").scaled(scale)
                 for i, item in enumerate(GRID[1:-1], 1))


def seam_errors(base, obs, scale):
    """Compare adjacent 0876 regions at three crossings using x=0, linear y and centered Ez."""
    from .run import GRID

    obs.require_recorded_window()
    if (len(obs.source.particle_id) != 3 or set(obs.directions) != {-1, 1}
            or any(v is not None for v in (obs.selected_plane, obs.selected_direction, obs.selected_crossing))):
        raise ValueError("Expected complete two-way observations for three particles")
    planes = seam_planes(scale)
    if not set(planes) <= set(obs.planes):
        raise ValueError("Missing scaled seam plane")
    for i, plane in enumerate(planes, 1):
        points = obs.position_m[obs.plane_index == obs.planes.index(plane)] / (.001*scale)
        if not len(points) or np.max(abs(points[:, 0])) >= 1e-10:
            raise ValueError("Missing crossing or outside x=0 slice")
        z, loc = GRID[i][3][3], points[:, 1]
        pairs = []
        for j in (i, i+1):
            origin, h, size, box = GRID[j]
            if np.any((loc < box[1]) | (loc > box[2])):
                raise ValueError("Crossing outside adjacent coverage")
            iz = round((z-origin[2])/h[2])
            v = (loc-origin[1])/h[1]
            lo = v.astype(int)
            r = v-lo
            nodes, pitch = potential_nodes(base/"0876"/f"{j}.pa",
                (np.arange(iz-1, iz+2)[:, None, None], np.stack([lo, lo+1]), 0),
                mirror_x=True, size_xyz=size, pitch_mm=h)
            a = nodes[:, 0]*(1-r)+nodes[:, 1]*r
            pairs.append([a[1], (a[0]-a[2])/(2*pitch[2]*scale)])
        dv, de = np.abs(np.subtract(*pairs)).max(axis=1)
        yield dict(z_mm=z*scale, crossings=len(loc), delta_v=float(dv), delta_ez_v_m=float(de))
