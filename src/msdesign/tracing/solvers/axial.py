"""Shared axial motion, launch conditions and scientific boundary decisions."""

from bisect import bisect_right
from dataclasses import dataclass
from sys import float_info

import numpy as np

from ...fields.electric import AxialField, AxialVoltages
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import array64, real64
from ..motion import MotionOrigin
from ..observations import Observation
from ..snapshots import Snapshots
from .propagation import Crossings, cutoffs, stop_key
from ..terminal import Attribution, BoundaryEvent, BoundaryKind, State, StopReason


@dataclass(frozen=True, slots=True)
class Segment:
    """One monotone or waiting interval. Keep the actual endpoints on the experiment clock."""
    particle_id: int
    zone: int
    start: State
    end: State
    acceleration_m_s2: float

    @property
    def start_s(self):
        return self.start.time_s

    @property
    def end_s(self):
        return self.end.time_s

    def state(self, time_s):
        t = real64(time_s)
        if not self.start_s <= t <= self.end_s:
            raise ValueError("Cannot extrapolate analytical segment")
        if t == self.end_s:
            return self.end
        p, v = ballistic(self.start, self.acceleration_m_s2, t-self.start_s)
        return State(t, p, v)


def ballistic(start, acceleration, dt):
    dt = np.asarray(dt, dtype=float)
    velocity = np.broadcast_to(start.velocity_m_s, dt.shape+(3,)).copy()
    position = np.array(start.position_m) + velocity*dt[..., None]
    position[..., 2] += acceleration*dt*dt/2
    velocity[..., 2] += acceleration*dt
    return position, velocity


@dataclass(frozen=True, slots=True)
class Turn:
    particle_id: int
    state: State
    zone: int


@dataclass(frozen=True)
class AxialTrace:
    observation: Observation
    segments: tuple[Segment, ...]
    turns: tuple[Turn, ...]
    field: AxialField | AxialVoltages
    stop_s: float | None
    duration_s: float | None
    end_electrodes: tuple[ObservationPlane, ...]
    stop_key: tuple[int, int, int] | None

    def snapshots_at(self, time_s, *, velocity_side=None, max_gap_s=None):
        """Use the original constant-acceleration solution on (start, end], including turns."""
        if max_gap_s is not None:
            raise ValueError("Analytical segments do not accept interpolation intervals")
        times = array64(time_s)
        if times.ndim != 1 or not times.size or np.any(np.diff(times) <= 0):
            raise ValueError("Specify strictly increasing experiment times")
        if velocity_side not in (None, "before", "after"):
            raise ValueError("Select before or after")
        source, ends = self.observation.source, self.observation.ends
        columns = {int(pid): i for i, pid in enumerate(source.particle_id)}
        points = np.full((len(times), len(columns), 3), np.nan)
        velocity = None if velocity_side is None else np.full_like(points, np.nan)
        for segment in self.segments:
            col = columns[segment.particle_id]
            start, stop = np.searchsorted(times, [segment.start_s, segment.end_s], side="right")
            if start == stop:
                continue
            p, v = ballistic(segment.start, segment.acceleration_m_s2, times[start:stop]-segment.start_s)
            if times[stop-1] == segment.end_s:
                p[-1], v[-1] = segment.end.position_m, segment.end.velocity_m_s
            points[start:stop, col] = p
            if velocity is not None:
                velocity[start:stop, col] = v
        # A particle can terminate on its birth surface without any finite segment.
        rows = np.searchsorted(times, source.time_s)
        born = np.flatnonzero(times[rows.clip(max=len(times)-1)] == source.time_s)
        points[rows[born], born] = source.position_m[born]
        if velocity is not None:
            velocity[rows[born], born] = source.velocity_m_s[born]
        return Snapshots(source, times, source.particle_id, points, ends, origin=self.observation.origin,
                         velocity_m_s=velocity, velocity_side=velocity_side)

    def require_conditions(self, field, *, planes=(), stop_s=None, duration_s=None,
                           end_electrodes=(), stop_on=None):
        """Compare propagation inputs without replaying any trajectory points."""
        if (self.stop_s != (None if stop_s is None else real64(stop_s))
                or self.duration_s != (None if duration_s is None else real64(duration_s))):
            raise ValueError("Axial cutoff or duration mismatch")
        if self.field != field:
            raise ValueError("Axial segments, fields or drives mismatch")
        planes = tuple(planes)
        if (self.observation.planes != planes or self.end_electrodes != tuple(end_electrodes)
                or self.stop_key != stop_key(planes, stop_on)):
            raise ValueError("Axial planes, end electrodes or stop conditions mismatch")


def launch_zone(edges, z, vz, acceleration):
    """Outside indices denote immediate exits. Never guess a side at a discontinuity."""
    right = int(np.searchsorted(edges, z, side="right")) - 1
    if right < 0 or edges[right] != z or vz > 0:
        return right
    left = right - 1
    if vz < 0:
        return left
    if left < 0:
        return left if acceleration(right) < 0 else right
    if right == len(edges) - 1:
        return right if acceleration(left) > 0 else left
    sign = np.sign(acceleration(left))
    if sign != np.sign(acceleration(right)):
        raise ValueError("Ambiguous departure at rest between opposing axial accelerations")
    return left if sign < 0 else right


def _boundary(state, electrodes, sign):
    plate = electrodes.get(state.position_m[2])
    if plate is not None and plate.in_aperture(state.position_m):
        event = BoundaryEvent(state.time_s, BoundaryKind.ELECTRODE, Attribution.MODEL, plate.key)
        return StopReason.CONTACT, event
    return StopReason.DOMAIN_EXIT, BoundaryEvent(state.time_s, BoundaryKind.OUTER, Attribution.DOMAIN,
                                                  ("axial", "z+" if sign > 0 else "z-"))


def propagate(source, field, planes, stop_s, duration_s, end_electrodes, stop_on, *, advance, method, trial):
    """The two algorithms independently locate the next edge, turn and plane crossings."""
    if type(field) not in (AxialField, AxialVoltages):
        raise ValueError("Axial tracing requires piecewise constant spacetime field")
    limits = cutoffs(source, stop_s, duration_s)
    events = Crossings(planes, stop_on)
    if any(p.normal != (0., 0., 1.) for p in events.planes):
        raise ValueError("Axial tracing requires positive z plane normals")
    edges, breaks = field.edges_m, field.breaks_s
    z = source.position_m[:, 2]
    if np.any((z < edges[0]) | (z > edges[-1])):
        raise ValueError("Birth outside axial field")
    plates = {}
    for plate in end_electrodes:
        if (type(plate) is not ObservationPlane or plate.z_m not in (edges[0], edges[-1])
                or plate.z_m in plates or any(other.key == plate.key for other in plates.values())):
            raise ValueError("End electrodes require unique domain endpoints and instance/body names")
        plates[plate.z_m] = plate

    q_m = source.species.charge_to_mass_c_kg
    segments, turns = [], []
    for pid, t, p, v, stop in zip(source.particle_id, source.time_s, source.position_m,
                                  source.velocity_m_s, limits, strict=True):
        state = State(t, p, v)
        zone = None
        resting_from = None
        reason, boundary = StopReason.DURATION, None
        while state.time_s < stop:
            t, z, vz = state.time_s, state.position_m[2], state.velocity_m_s[2]
            if zone is None:
                zone = launch_zone(edges, z, vz, lambda i: q_m * field.ez_at(i, t))
            if not 0 <= zone < len(edges)-1:
                reason, boundary = _boundary(state, plates, zone)
                break
            acceleration = q_m * field.ez_at(zone, t)
            sign = int(np.sign(vz or acceleration))
            edge = edges[zone + (sign > 0)]
            k = bisect_right(breaks, t)
            deadline = min(stop, breaks[k]) if k < len(breaks) else stop
            dt, point, velocity, candidates = advance(state, acceleration, edge, deadline, events.planes)
            if resting_from is not None and sign:
                # The outgoing leg shares a rounded extremum, including when
                # displacement and starting coordinate cancel near z = 0.
                incoming, turn, error = resting_from
                if sign != incoming:
                    turns.append(turn)
                candidates = [hit for hit in candidates if abs(events.planes[hit[1]].z_m-z) > error]
                resting_from = None
            arrival = events.record(pid, t, candidates)
            if arrival is not None:
                dt, point, velocity = arrival
            time = deadline if dt == deadline-t else t + dt
            if not t < time <= deadline:
                raise ArithmeticError("Clock cannot resolve consecutive events")
            end = State(time, point, velocity)
            segments.append(Segment(int(pid), zone, state, end, acceleration))
            state = end

            at_edge = sign and point[2] == edge
            if at_edge and edge in plates and plates[edge].in_aperture(point):
                reason, boundary = _boundary(state, plates, sign)
                break
            if arrival is not None:
                reason = StopReason.PLANE
                break
            if vz and velocity[2] == 0:
                error = 16*float_info.epsilon*(abs(z) + 2*abs(point[2]-z))
                resting_from = sign, Turn(int(pid), state, zone), error
            elif at_edge:
                zone += sign
                if not 0 <= zone < len(edges)-1:
                    reason, boundary = _boundary(state, plates, sign)
                    break
            if time == deadline and velocity[2] == 0:
                zone = None
        events.finish(pid, reason, state.time_s, state.position_m, state.velocity_m_s, boundary=boundary)

    observation = events.observation(source, method, origin=MotionOrigin(source, trial))
    return AxialTrace(observation, tuple(segments), tuple(turns), field,
                      None if stop_s is None else float(stop_s), None if duration_s is None else float(duration_s),
                      tuple(plates.values()), events.stop_key)
