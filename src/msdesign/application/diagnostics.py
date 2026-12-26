"""Offline comparisons on retained observation rows and their actual birth populations."""

import numpy as np

from ..analysis.beam.comparison import compare_members
from ..analysis.beam.population import event_totals
from ..analysis.fields.quality import compare_fields, lorentz_force_n
from ..analysis.optics.phase_space import transverse
from ..analysis.statistics import moments
from ..fields.samples import Readings
from ..geometry.shapes import ObservationPlane
from ..particles.release import ParticleRelease
from ..physics.kinematics import kinetic_energy_j
from ..physics.quantities import real64, vector
from ..physics.species import ELEMENTARY_CHARGE_C, Species
from ..tracing.motion import MotionOrigin
from ..tracing.observations import Observation
from ..tracing.terminal import TrackEnd
from .signals import CROSSING_FIELDS, acquire


def _species(result):
    return Species(result["species_name"], result["mass_kg"], result["charge_c"])


def _source(result):
    return ParticleRelease(_species(result), result["birth_id"], result["weight"], result["birth_time_s"],
                           result["birth_position_m"], result["birth_velocity_m_s"], cohort=result["cohort"],
                           state_kind=result["state_kind"], weight_kind=result["weight_kind"],
                           weight_basis=result["weight_basis"])


def energy_ev(result, velocity_m_s):
    return kinetic_energy_j(_species(result), velocity_m_s)/ELEMENTARY_CHARGE_C


def recorded_plane(result):
    p = result["hit_plane"]
    return ObservationPlane(p["name"], p["center_m"], normal=p["normal"], radius_m=p["radius_m"],
                            inner_radius_m=p.get("inner_radius_m", 0.), half_widths_m=p.get("half_widths_m"),
                            width_axis=p.get("width_axis"))


def crossing_issue(result):
    """Explain whether a report supplies the inputs for offline detector response."""
    if result.get("event_complete") is not True or "duration_s" not in result:
        return "This report does not establish a complete two-way crossing window"
    if missing := CROSSING_FIELDS.difference(result):
        return "Missing crossing evidence: " + ", ".join(sorted(missing))
    if result["weight_kind"] != "count":
        return f"Weight kind is {result['weight_kind']}. All detector modes require physical count weights."
    return ""


def from_crossings(result, detector):
    """Repeat the detector stage on the recorded plane. Never treat first arrivals as all incidents."""
    if detector.mode == "off":
        raise ValueError("Select a detector response first")
    if reason := crossing_issue(result):
        raise ValueError(reason)
    source, plane = _source(result), recorded_plane(result)
    if source.birth_digest != result["birth_digest"]:
        raise ValueError("The report does not match its birth population")
    # A passive crossing only needs the terminal coverage, reason and loss. Do not infer contact states.
    ends = tuple(TrackEnd(pid, reason, complete=True, stop_s=t if np.isfinite(t) else None, loss=loss or None)
                 for pid, reason, t, loss in zip(source.particle_id, result["end_reason"],
                                                result["end_time_s"], result["end_loss"], strict=True))
    trial = result.get("motion_trial") or result.get("signal_info", {}).get("source")
    observation = Observation((plane,), (-1, 1), result["event_id"], result["event_time_s"],
                              result["event_position_m"], result["event_velocity_m_s"],
                              np.zeros(len(result["event_id"]), dtype=np.int64), result["event_direction"],
                              result["event_crossing"], ends, source=source, method=result["method"],
                              origin=MotionOrigin(source, trial))
    data = acquire(detector, observation, plane, result["hit_plane"]["direction"], result["duration_s"])
    if result.get("retained_index") is not None:
        data["retained_index"] = result["retained_index"]
    return data


def capture_fraction(result):
    """Original weighted population inside the capture region at the selected preflight peak."""
    source = _source(result)
    captured = source.rows_for(result["selected_ids"], coverage="subset")
    return event_totals(source, parent_rows=captured).parent_fraction


def arrivals(result):
    """First directed passage. Keep the installed transverse basis on reversed crossings."""
    pose = recorded_plane(result).placement
    rows = _source(result).rows_for(result["hit_id"], coverage="subset")
    w = result["weight"][rows]
    if not np.any(w > 0):
        raise ValueError("No positive weight reached this plane")
    rays = transverse(pose.local_position(result["hit_position_m"]), pose.local_vector(result["hit_velocity_m_s"]),
                      weights=w, direction=result["hit_plane"]["direction"], min_axial_speed_m_s=0.)
    return rays, moments(result["hit_time_s"], weights=w), w


def paired(left, right):
    """A shared integer alone is insufficient to pair two simulated particles."""
    source = _source(left)
    source.matching_rows(_source(right))
    if (recorded_plane(left) != recorded_plane(right)
            or left["hit_plane"]["direction"] != right["hit_plane"]["direction"]):
        raise ValueError("Different observation surfaces or crossing directions")
    members = compare_members(source, left_ids=left["hit_id"], right_ids=right["hit_id"])
    return members, members.difference(left["hit_time_s"], right["hit_time_s"])


def samples(result, quantity, index):
    """One physical instant. Keep the force expression distinct from displayed E."""
    source = "force_expression" if quantity == "force_field_v_m" else "query"
    stage = "electric_v_m" if source == "force_expression" else quantity
    values = result[quantity][index]
    status = result.get(quantity+"_status")
    if status is None:
        valid = np.isfinite(values if values.ndim == 1 else values[:, 0])
        status = np.where(valid, "valid", "missing")
    else:
        status = status[index]
    return Readings(stage, "probe", result["points_m"], result["field_time_s"][index],
                    values, status=status, source=source)


def probe_difference(left, right, quantity, index):
    reference = samples(left, quantity, index)
    rows = np.flatnonzero(right["field_time_s"] == reference.time_s)
    if rows.size != 1:
        raise ValueError("No unique matching probe time")
    return compare_fields(reference, samples(right, quantity, int(rows[0])))


def force(result, index, *, charge_e, velocity_m_s):
    """Field force on the explicitly entered test state, only from retained probes."""
    key = "force_field_v_m" if "force_field_v_m" in result else "electric_v_m"
    electric = samples(result, key, index) if key in result else None
    magnetic = samples(result, "magnetic_t", index) if "magnetic_t" in result else None
    velocity = np.broadcast_to(vector(velocity_m_s, 3), result["points_m"].shape)
    return lorentz_force_n(electric, magnetic, velocity_m_s=velocity,
                           charge_c=real64(charge_e)*ELEMENTARY_CHARGE_C)


def preview(study, *, design=None):
    """Realize one source preview with the same release and plane rules as the run."""
    from .simulation import births, observation_plane

    study = study.resolved(design)
    if study.action == "geometry":
        return dict(points_m=())
    if study.action in ("field", "magnetostatic", "voltages"):
        return dict(points_m=study.points_m if study.action != "voltages" else ())
    source = births(study.source)
    plane = observation_plane(study)
    return dict(birth_id=source.particle_id, birth_digest=source.birth_digest,
                birth_time_s=source.time_s, birth_position_m=source.position_m,
                birth_velocity_m_s=source.velocity_m_s, points_m=study.points_m,
                hit_plane=dict(name=plane.name, center_m=plane.center_m, normal=plane.normal,
                               radius_m=plane.radius_m, inner_radius_m=plane.inner_radius_m,
                               half_widths_m=plane.half_widths_m, width_axis=plane.width_axis,
                               direction=study.plane.direction))
