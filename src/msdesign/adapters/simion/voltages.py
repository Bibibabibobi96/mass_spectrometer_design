"""Fast Adjust settings and dynamic workbench callbacks for one mapped PA."""

from bisect import bisect_right
from dataclasses import dataclass
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from ...fields.drive import StaticDrive
from ...fields.wiring import DriveTable
from ...physics.quantities import Channel, immutable, real64
from ..voltages import expressions
from .geometry import numbered_voltages
from .inputs import _number, _wire, array_header, birth_binding, selected_window


@dataclass(frozen=True)
class VoltageSettings:
    fast_adjust_v: Mapping[int, float]
    inputs: Mapping[Channel, str]
    breaks_s: tuple[float, ...]
    program: str
    drives: DriveTable

    @property
    def breaks_us(self):
        return tuple(real64(x*1e6) for x in self.breaks_s)


def scalable_inputs(table, keys):
    """Physical supply values, before SIMION chooses the orientation of each PA+ response."""
    if type(table) is not DriveTable or table.wiring is None or any(
            type(d) is not StaticDrive for d in table.channels.values()):
        raise ValueError("Combined PA requires fixed wiring and static supplies")
    offset, directions = table.input_responses(keys)
    if any(offset.values()):
        directions[None] = offset
    rows, panel = [], {}
    for key, column in directions.items():
        values = [column[g] for g in keys]
        if not any(values):
            raise ValueError("Empty PA+ response")
        rows.append([list(key) if key else None, values])
        panel[len(rows)] = table.channels[key].amplitude_v if key else 1.
    return rows, panel


def response_scales(carrier, meta, nodes):
    """Recover signed Fast Adjust multipliers using one PA# witness per physical group."""
    zyx = tuple(np.array([nodes[k] for k in range(1, len(nodes)+1)]).T[::-1])
    scales = {}
    for i, (_, column) in enumerate(meta["directions"], 1):
        path = carrier.with_suffix(f".pa{i}")
        shape, _, _, _, maximum, offset = array_header(path, meta["shape"], np.multiply(meta["pitch_m"], 1e3))
        raw = np.memmap(path, mode="r", dtype="<f8", offset=offset, shape=shape)[zyx]
        values = raw - 2*maximum
        j = np.argmax(np.abs(column))
        scale = np.copysign(column[j], column[j]*values[j])
        peak = abs(values[j])
        if (not np.isfinite(raw).all() or np.any(raw <= maximum) or not peak
                or not np.allclose(values/peak, np.asarray(column)/scale, rtol=0., atol=1e-10)):
            raise ValueError("PA+ response differs from the declared wiring direction")
        scales[i] = float(scale)
    return scales


def voltage_settings(table, groups, *, display_s, window_s=None, record=False, separate=False):
    """Static groups remain in Fast Adjust. Time is the absolute workbench clock."""
    panel = MappingProxyType(numbered_voltages(groups, table.voltages_v(display_s)))
    keys = sorted(groups, key=groups.get)

    dynamic = {key for key, d in table.channels.items() if type(d) is not StaticDrive}
    if not dynamic:
        return VoltageSettings(panel, MappingProxyType({}), (), "", table)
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
        window_s=window_s, groups=keys, active_groups=dynamic, prefix="_ms_")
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
        lines.append("  return {"+",".join(f"[{groups[k]}]={v}" for k,v in outputs.items())+"}")
    else:
        lines.extend(f"  adj_elect{groups[k]:02d} = {v}" for k,v in outputs.items())
    if record and not separate:
        values = ",".join(f"adj_elect[{i}]" for i in sorted(groups.values()))
        lines.append(f"  drive_row('v',{values})")
    lines.append("end")
    times = ",".join(switches.get(t, _number(t*1e6)) for t in breaks)
    lines.append("reset_edges = function() return {"+times+"} end")
    return VoltageSettings(panel, MappingProxyType(names), breaks, "\n".join(lines), table)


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


def _drive_rows(work, source):
    with (work/"config.lua").open(encoding="ascii") as config:
        if config.readline().strip() != birth_binding(source):
            raise ValueError("Drive record differs from birth population")
        meta = json.loads(config.readline().removeprefix("-- msdesign terminal "))
    keys = tuple(map(tuple, meta["drive_groups"]))
    edges_s = meta["breaks_s"]
    edges_us = [x*1e6 for x in edges_s]
    with (work/"drive.jsonl").open(encoding="ascii") as rows:
        for line in rows:
            v = json.loads(line)
            e = json.loads(next(rows, "null"))
            if (not e or len(v) != 3+len(keys) or len(e) not in (10, 11) or v[0] != "v" or e[0] != "e"
                    or v[1:3] != e[1:3] or type(v[1]) is not int or not 1 <= v[1] <= len(source.particle_id)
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
            yield v, e, name, keys, edges_us, edges_s


def drive_samples(flight):
    """Stream native field evaluations, including repeated RK stages, never the stop guard."""
    found = False
    for v, e, name, keys, edges_us, edges_s in _drive_rows(flight.work, flight.source):
        track = flight.tracks[v[1]-1]
        if track.time_s[0]*1e6 <= v[2] <= np.nextafter(track.time_s[-1]*1e6, np.inf):
            found = True
            yield DriveSample(int(flight.source.particle_id[v[1]-1]),
                              _clock_s(v[2], edges_us, edges_s, track.time_s[0]),
                              MappingProxyType(dict(zip(keys, v[3:]))), immutable(np.array(e[3:6])*1e-3),
                              e[6], immutable(np.array(e[7:10])*1e3), name)
    if not found:
        raise ValueError("No paired drive callbacks during trajectory")


def _accepted_fields_v_m(work, source, states, births_us):
    """Join before unit conversion. Adjacent native RK trials can round to the same SI point."""
    indices = [{tuple(row): i for i, row in enumerate(rows)} for rows in states]
    fields = [np.full((len(rows), 3), np.nan) for rows in states]
    for _, e, *_ in _drive_rows(work, source):
        slot = e[1]-1
        i = indices[slot].get((e[2]-births_us[slot], *e[3:6]))
        if i is None:
            continue
        values = fields[slot]
        if not np.isnan(values[i, 0]) and not np.array_equal(values[i], e[7:10]):
            raise ValueError("Conflicting fields at one accepted state")
        values[i] = e[7:10]
    for pid, rows, values in zip(source.particle_id, states, fields, strict=True):
        jumps = np.flatnonzero(np.diff(rows[:, 0]) == 0)
        values[jumps] = values[jumps+1]
        if np.isnan(values).any():
            raise ValueError(f"Missing field at accepted state for particle {pid}")
        values *= 1e3
    return tuple(map(immutable, fields))
