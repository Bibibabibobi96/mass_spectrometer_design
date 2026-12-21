"""Fast Adjust settings and dynamic workbench callbacks for one mapped PA."""

from bisect import bisect_right
from dataclasses import dataclass
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from ...fields.drive import StaticDrive
from ...fields.wiring import Channel
from ...physics.quantities import immutable, real64
from ..voltages import expressions
from .geometry import numbered_voltages
from .inputs import _number, _wire, birth_binding, selected_window


@dataclass(frozen=True)
class VoltageSettings:
    fast_adjust_v: Mapping[int, float]
    inputs: Mapping[Channel, str]
    breaks_s: tuple[float, ...]
    program: str

    @property
    def breaks_us(self):
        return tuple(real64(x*1e6) for x in self.breaks_s)


def voltage_settings(table, groups, *, display_s, window_s=None, record=False, separate=False):
    """Static groups remain in Fast Adjust. Time is the absolute workbench clock."""
    panel = MappingProxyType(numbered_voltages(groups, table.voltages_v(display_s)))
    dynamic = {key for key, d in table.channels.items() if type(d) is not StaticDrive}
    if not dynamic:
        return VoltageSettings(panel, MappingProxyType({}), (), "")
    if table.wiring is not None:
        dynamic = {k for k, row in table.wiring.rows.items() if dynamic.intersection(row.gains)}

    lookups, switches = [], {}
    breaks = table.breaks_s
    indices = {t: i for i, t in enumerate(breaks, 1)}

    def clock(edge):
        if edge in indices:
            return switches.setdefault(edge, f"_ms_switch{indices[edge]}_us")
        return _number(edge*1e6)

    def interval(d):
        start, stop = (f"({clock(t)}/1e6)" for t in (d.start_s, d.stop_s))
        return start, stop, f"({stop}-{start})"

    def choose(edge, before, after, *, inclusive=False, fixed=False):
        op = "<=" if inclusive else "<"
        at = _number(edge*1e6) if fixed else clock(edge)
        return f"((ion_time_of_flight{op}{at}) and ({before}) or ({after}))"

    def sampled(d, name):
        lookups.append(f"local {name} = sample_table({_wire([t*1e6 for t in d.breaks_s])},"
                       f"{_wire(d.samples)}, {_wire(d.interpolation == 'linear')})")
        return name+"(ion_time_of_flight)"

    names, parameters, inputs, outputs = expressions(
        table, math_prefix="math.", choose=choose, interval=interval, sampled=sampled,
        window_s=window_s, groups=dynamic, prefix="_ms_")
    edges = tuple(real64(x*1e6) for x in breaks)
    if len(set(edges)) != len(edges):
        raise ValueError("Microsecond clock cannot resolve switch edges")
    parameters.update({name: t*1e6 for t, name in sorted(switches.items())})
    lines = [f"adjustable {k} = {_number(v)}" for k, v in parameters.items()]
    lines.extend(lookups)
    lines += ["local function contact_voltages()" if separate else "function segment.fast_adjust()",
              "  local ms_t = ion_time_of_flight*1e-6"]
    lines.extend(f"  local {key} = {value}" for key, value in inputs.items())
    if separate:
        lines.append("  return {"+",".join(f"[{groups[k]}]={outputs[k]}" for k in sorted(dynamic))+"}")
    else:
        lines.extend(f"  adj_elect{groups[k]:02d} = {outputs[k]}" for k in sorted(dynamic))
    if record and not separate:
        values = ",".join(f"adj_elect[{i}]" for i in sorted(groups.values()))
        lines.append(f"  drive_row('v',{values})")
    lines.append("end")
    times = ",".join(switches.get(t, _number(t*1e6)) for t in breaks)
    lines.append("reset_edges = function() return {"+times+"} end")
    return VoltageSettings(panel, MappingProxyType(names), breaks, "\n".join(lines))


class DriveSample(NamedTuple):
    particle_id: int
    time_s: float
    voltages_v: Mapping[Channel, float]
    position_m: np.ndarray
    potential_v: float
    field_v_m: np.ndarray
    field_source: str | None


def _clock_s(us, edges_us, edges_s, birth_s=0.):
    # Match the native trajectory's elapsed-us clock, including its rounding.
    i = bisect_right(edges_us, us)
    if i and edges_us[i-1] == us:
        return edges_s[i-1]
    t = birth_s+(us-birth_s*1e6)*1e-6
    if i and t < edges_s[i-1]:
        return edges_s[i-1]
    if i < len(edges_s) and t >= edges_s[i]:
        return np.nextafter(edges_s[i], -np.inf)
    return t


def drive_samples(flight):
    """Stream native field evaluations, including repeated RK stages, never the stop guard."""
    with (flight.work/"config.lua").open(encoding="ascii") as config:
        if config.readline().strip() != birth_binding(flight.source):
            raise ValueError("Drive record differs from birth population")
        meta = json.loads(config.readline().removeprefix("-- msdesign terminal "))
    keys = tuple(map(tuple, meta["drive_groups"]))
    edges_s = meta["breaks_s"]
    edges_us = [x*1e6 for x in edges_s]
    with (flight.work/"drive.jsonl").open(encoding="ascii") as rows:
        found = False
        for line in rows:
            v = json.loads(line)
            e = json.loads(next(rows, "null"))
            if (not e or len(v) != 3+len(keys) or len(e) not in (10, 11) or v[0] != "v" or e[0] != "e"
                    or v[1:3] != e[1:3] or type(v[1]) is not int or not 1 <= v[1] <= len(flight.tracks)
                    or not np.isfinite(v[2:]+e[3:]).all()):
                raise ValueError("Unpaired or invalid voltage and field callbacks")
            name = None
            if "windows" in meta:
                regions = meta["windows"]
                if len(e) != 11 or type(e[10]) is not int or not 1 <= e[10] <= len(regions):
                    raise ValueError("Missing actual field PA ID")
                chosen = selected_window(regions, e[3:6])
                if chosen is not regions[e[10]-1]:
                    raise ValueError("Field PA differs from required window")
                name = chosen["source"]
            elif "collision" in meta:
                if len(e) != 11 or type(e[10]) is not int or e[10] != 1:
                    raise ValueError("Unexpected field source in separate contact mode")
                name = "carrier"
            track = flight.tracks[v[1]-1]
            if track.time_s[0]*1e6 <= v[2] <= np.nextafter(track.time_s[-1]*1e6, np.inf):
                found = True
                yield DriveSample(int(flight.source.particle_id[v[1]-1]),
                                  _clock_s(v[2], edges_us, edges_s, track.time_s[0]),
                                  MappingProxyType(dict(zip(keys, v[3:]))), immutable(np.array(e[3:6])*1e-3),
                                  e[6], immutable(np.array(e[7:10])*1e3), name)
        if not found:
            raise ValueError("No paired drive callbacks during trajectory")


def accepted_fields_v_m(flight):
    """Fields at accepted states, in track order. Ignore RK trials at other positions."""
    slots, fields = {}, []
    for track in flight.tracks:
        values = np.full_like(track.position_m, np.nan)
        fields.append(values)
        slots[track.particle_id] = (track.position_m, dict(zip(track.time_s, range(len(values)))), values)
    for row in drive_samples(flight):
        x, index, values = slots[row.particle_id]
        i = index.get(row.time_s)
        if i is None or not np.array_equal(x[i], row.position_m):
            continue
        if not np.isnan(values[i, 0]) and not np.array_equal(values[i], row.field_v_m):
            raise ValueError("Conflicting fields at one accepted state")
        values[i] = row.field_v_m
    for track, values in zip(flight.tracks, fields, strict=True):
        jumps = np.flatnonzero(np.diff(track.time_s) == 0)
        values[jumps] = values[jumps+1]
        if np.isnan(values).any():
            raise ValueError(f"Missing field at accepted state for particle {track.particle_id}")
    return tuple(map(immutable, fields))
