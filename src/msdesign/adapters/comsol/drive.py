"""Drive installed electrodes in a bounded domain. Read stored fields and native particle states."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from ...fields.electric import UniformField
from ...fields.accuracy import FieldAccuracy
from ...fields.samples import Readings
from ...geometry.extent import Extent
from ...geometry.electrodes import (
    definition_signature, grid_members, members, physical_name, potential_groups, require_axial_half_turn,
)
from ...geometry.solids import KernelRequired
from ...invocations.operation import InputFiles
from ...particles.release import ParticleRelease
from ...physics.quantities import array64, boolean, immutable, integer, real64
from ...physics.species import AVOGADRO_MOL_INV, ELEMENTARY_CHARGE_C
from ...tracing.motion import MotionOrigin, SampledTrack
from ...tracing.snapshots import Snapshots
from ...tracing.terminal import TrackEnd
from ..gas import ElasticBath, step_edge
from .batch import _model_request, _run_model, _settings
from .geometry import GRID_RENDER_RTOL, _ids
from .voltages import boundary_expression, voltage_settings
from .terminal import WallBinding, _check_birth, _end


@dataclass(frozen=True)
class CollisionSamples:
    """Cumulative counts and, on request, the last recorded collision at each output."""
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    counts: np.ndarray
    end: TrackEnd
    last_collision_s: np.ndarray | None = None

    def collision_times_s(self):
        if self.last_collision_s is None or (np.diff(self.counts) > 1).any():
            raise ValueError("Missing individual collision times within one frame")
        return immutable(self.last_collision_s[1:][np.diff(self.counts) == 1])


@dataclass(frozen=True)
class StoredField:
    """Only stored field frames. Model times are relative to the recorded experiment origin."""
    time_s: np.ndarray
    probes_m: np.ndarray
    potential_v: np.ndarray
    field_v_m: np.ndarray
    force_field_v_m: np.ndarray
    recovered_field_v_m: np.ndarray | None

    def readings(self, frame, *, quantity, condition, source):
        """One stored field frame, never a particle frame or an integration callback."""
        i = integer(frame)
        if not 0 <= i < len(self.time_s):
            raise ValueError("Select an existing field frame")
        if quantity == "potential_v" and source == "raw":
            values = self.potential_v
        elif quantity == "electric_v_m":
            values = {"raw": self.field_v_m, "recovered": self.recovered_field_v_m,
                      "force_expression": self.force_field_v_m}.get(source)
        else:
            values = None
        if values is None:
            raise ValueError("No recorded field at this processing stage")
        return Readings(quantity, condition, self.probes_m, self.time_s[i], values[i], source=source)


@dataclass(frozen=True)
class ElectrodeResult(StoredField):
    work: Path
    source: ParticleRelease
    particle_time_s: np.ndarray
    walls: tuple[WallBinding, ...]
    tracks: tuple[SampledTrack, ...] | None
    collisions: tuple[CollisionSamples, ...] | None = None
    mesh_edges_m: tuple[tuple[int, float], ...] = ()
    origin: MotionOrigin | None = None
    grid_faces: tuple[tuple[int, ...], ...] = ()  # Installed grid order, never terminal wall numbers.

    def snapshots_at(self, time_s, *, velocity_side=None, max_gap_s=None):
        if self.tracks is not None and velocity_side != "recorded":
            return Snapshots.from_tracks(self.source, self.tracks, time_s,
                                         velocity_side=velocity_side, max_gap_s=max_gap_s)
        if max_gap_s is not None or velocity_side not in (None, "recorded"):
            raise ValueError("Cannot interpolate frames or infer velocities around hidden collisions")
        return self.recorded_snapshots(time_s, velocity=velocity_side == "recorded")

    def recorded_snapshots(self, time_s, *, velocity=False):
        """Use only saved frames. Neither cross a hidden collision nor extend a frozen tail."""
        times = array64(time_s)
        if times.ndim != 1 or not np.isin(times, self.particle_time_s).all():
            raise ValueError("Specify recorded experiment time without interpolation")
        samples = self.collisions if self.tracks is None else self.tracks
        position = np.full((len(times), len(samples), 3), np.nan)
        speed = np.full_like(position, np.nan) if boolean(velocity) else None
        for column, sample in enumerate(samples):
            rows = np.searchsorted(sample.time_s, times).clip(max=len(sample.time_s)-1)
            exact = sample.time_s[rows] == times
            position[exact, column] = sample.position_m[rows[exact]]
            if speed is not None:
                speed[exact, column] = sample.velocity_m_s[rows[exact]]
        return Snapshots(self.source, times, self.source.particle_id, position, tuple(s.end for s in samples),
                         origin=self.origin, velocity_m_s=speed, velocity_side="recorded" if velocity else None)


def _time_grid(times, events, epoch, step):
    # Integration resolves both sides of each switch. Never merge distinct waveform edges.
    end = times[-1]
    switches = {t for t in events if 0 <= t <= end}
    grid = np.unique([0., *switches, end])
    eps = 4*np.spacing(max(abs(epoch), abs(epoch+end), end))
    # The same experiment instant may appear as 5.3-5 or as 0.3. Keep the
    # native edge in that case, never collapse distinct observations.
    required = np.union1d(grid, times[~np.isin(epoch+times, epoch+grid)])
    if (np.any(np.diff(required) <= eps) or np.any(np.diff(epoch+times) <= 0)
            or step <= eps):
        raise ValueError("Clock precision cannot resolve drive edges, samples or steps")
    # The particle study interpolates stored fields. A step spanning a jump
    # advances its impulse by half that interval, regardless of the particle step.
    guard = max(step*1e-4, 2*eps)
    edge = max(step*1e-7, 2*eps)
    # Anchor the integration lattice at birth. A future switch must not stretch
    # every preceding step, changing the trajectory that determined the switch.
    extra = np.arange(1, int(np.ceil(end/step)))*step
    guards = []
    for left, right in zip(grid, grid[1:]):
        for t, sign in ((left, 1), (right, -1)):
            gap = edge if t in switches else guard
            if right-left > 2*gap+eps:
                guards.append(t+sign*gap)
    # Discard nearby generated steps, never a requested observation.
    nodes = np.union1d(extra[extra < end], guards)
    i = np.searchsorted(required, nodes)
    keep = (required[i]-nodes > eps) & (nodes-required[i-1] > eps)
    # A generated guard can coincide with a lattice tick to within one ulp.
    # Preserve every required instant and keep only one synthetic neighbour.
    nodes = nodes[keep]
    return np.union1d(required, nodes[np.diff(nodes, prepend=-np.inf) > eps])


def _release_order(source):
    """One native release per distinct time, stable file order within each release."""
    if type(source) is not ParticleRelease or not len(source.time_s):
        raise ValueError("COMSOL requires a nonempty single-species population")
    epoch = float(source.time_s.min())
    order = np.argsort(source.time_s, kind="stable")
    births = source.time_s[order]
    offsets = births-epoch
    restored = epoch+offsets
    # Subtracting the epoch can lose one bit. Never merge releases or accept cancellation.
    if (np.any(np.nextafter(restored, births) != births)
            or np.any((np.diff(births) > 0) & (np.diff(offsets) <= 0))):
        raise ValueError("Clock precision cannot resolve distinct releases")
    return epoch, order, offsets


def _birth_table(source, order, offsets):
    starts, indices = np.unique(offsets, return_index=True)
    birth = np.c_[source.position_m, source.velocity_m_s][order]
    tables = [";".join(",".join(map(str, row)) for row in block.tolist())
              for block in np.split(birth, indices[1:])]
    return dict(birth_digest=source.birth_digest, release_times=",".join(map(str, starts.tolist())),
                birth="|".join(tables))


def _drive_inputs(nodes, drives, source, times_s, max_step_s, magnetic_field=None, *, max_particle_step_s=None):
    times = array64(times_s)
    step = real64(max_step_s)
    if (step <= 0 or times.ndim != 1 or times.size < 2 or times[0] != 0
            or not (np.diff(times) > 0).all()):
        raise ValueError("Expected positive step and rising times from zero at first birth")
    epoch, order, offsets = _release_order(source)
    if offsets[-1] >= times[-1]:
        raise ValueError("Model clock must recover births before observation end")
    plan = voltage_settings(drives, nodes, epoch_s=epoch, window_s=(epoch, epoch+times[-1]))
    if np.any((epoch+offsets != source.time_s[order]) & np.isin(offsets, tuple(plan.events_s))):
        raise ValueError("Clock precision cannot distinguish release from drive edge")
    times = _time_grid(times, plan.events_s, epoch, step)
    if max_particle_step_s is not None:
        particle_step = real64(max_particle_step_s)
        if not 0 < particle_step <= step:
            raise ValueError("Particle step limit must be positive and within field step limit")
        step = particle_step
    charge = source.species.charge_c/ELEMENTARY_CHARGE_C
    if charge == 0 or abs(charge-round(charge)) > 1e-12:
        raise ValueError("Reference ion requires nonzero integer charge state")
    settings = dict(count=len(nodes), step=step, times=" ".join(map(str, times.tolist())), field_rescale="off",
                    charge=round(charge), mass=source.species.mass_kg,
                    **_birth_table(source, order, offsets), **plan.potentials)
    if magnetic_field is not None:
        if (type(magnetic_field) is not UniformField or magnetic_field.value.magnetic_t is None
                or magnetic_field.value.electric_v_m is not None):
            raise ValueError("Specify uniform lab magnetic field separately")
        for axis, value in zip("xyz", magnetic_field.value.magnetic_t, strict=True):
            settings["par.ms_b"+axis+"_T"] = float(value)
    settings.update({"label."+tag: key for key, tag in nodes.items()})
    settings.update({"input."+name: key for key, name in plan.inputs.items()})
    settings.update({"var."+name: v for name, v in plan.variables.items()})
    settings.update({"par."+name: v for name, v in plan.parameters.items()})
    settings.update({"table."+name: ";".join(f"{t},{v}" for t, v in pairs)
                     for name, pairs in plan.tables.items()})
    return settings


def _clock(label, clock, expected):
    # Even one ulp can cross a switch.
    if clock.shape != expected.shape or not clock.size or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError(f"Invalid {label} clock {clock.shape}, expected {expected.shape}")
    changed = np.flatnonzero(clock != expected)
    if changed.size:
        i = changed[0]
        raise ValueError(f"{label} clock first differs at index {i} ({clock[i]} s vs {expected[i]} s) "
                         f"({len(changed)} differing frames)")


def _field_values(data, cfg, npoints):
    field = np.array(data["field"], dtype=float)
    times = np.fromstring(cfg["times"], sep=" ")
    columns = 4
    if "half_turn" in cfg:
        if cfg["half_turn"] != "z" or "recover" in cfg:
            raise ValueError("Invalid half-turn setting")
        columns = 10
    elif "recover" in cfg:
        if cfg["recover"] != "ppr":
            raise ValueError("Invalid field recovery")
        columns = 7
    _clock("Field", np.asarray(data["field_time_s"], dtype=float), times)
    if field.shape != (columns, len(times), npoints):
        raise ValueError("Transient field mismatch")
    invalid = ~np.isfinite(field)
    if invalid.any():
        component, frame, index = np.unravel_index(invalid.argmax(), field.shape)
        point = cfg["probes"].split(";")[index] if "probes" in cfg else index
        raise ValueError(f"Missing field column {component} at probe {point}, model time {times[frame]} s")
    return field


def _read_arrays(data, cfg, npoints):
    field = _field_values(data, cfg, npoints)
    t, track = (np.array(data[k], dtype=float) for k in ("time_s", "track"))
    _clock("Particle", t, np.fromstring(cfg.get("particle_times", cfg["times"]), sep=" "))
    if "bodies" not in cfg and not np.isfinite(track).all():
        raise ValueError("Transient particle mismatch")
    return t, field, track


@dataclass(frozen=True)
class DriveInputs:
    """Build one operation from a previously compiled class, without submitting it."""
    inputs: InputFiles
    bytecode: Path
    cores: int


def _run_drive(scope, bin_dir, version, settings, model, operation, check):
    settings = {**settings, "operation": operation}
    # Bind the original keys. Reopening retains the actual saved descriptions.
    native = {k: physical_name(v) if isinstance(v, tuple) and k.startswith(("label.", "input.")) else v
              for k, v in settings.items()}
    if isinstance(scope, DriveInputs):
        if scope.bytecode.name != "DriveRun.class":
            raise ValueError("Expected compiled DriveRun")
        return _model_request(scope.inputs, bin_dir, scope.bytecode, version, settings=native,
                              parameters=settings, readback=check, input_model=model,
                              space_bytes=None, cores=scope.cores)
    work, result = _run_model(scope, bin_dir, version, settings=native, parameters=settings,
                              readback=check, input_model=model, space_bytes=None, source_name="DriveRun")
    # A fresh result was validated before publication moved the workspace.
    if isinstance(result, ElectrodeResult) and result.work != work.absolute():
        result = replace(result, work=work.absolute())
    return work, result


def _gas_profile(settings, profile):
    # Dimensionless SI parameters remain editable in Global Definitions.
    if isinstance(profile.axis, str):
        axis, position = profile.axis, profile.axis
    else:
        settings.update({f"par.msgasn{a}": n for a, n in zip("xyz", profile.normal)})
        axis, position = "_s", "(" + "+".join(f"{a}*msgasn{a}" for a in "xyz") + ")"
    knots = []
    for i, x in enumerate(profile.knots_m):
        tag = f"msgas{axis}{i}_m"
        settings["par."+tag] = x
        knots.append(step_edge(profile, tag, ("x/1[m]", "y/1[m]", "z/1[m]"), "abs"))
    coord = f"({position}/1[m])"
    for name, series in zip(("n", "vx", "vy", "vz"),
                            zip(*((s.density_m3, *s.velocity_m_s) for s in profile.states))):
        tag = "msgas"+name
        if all(v == series[0] for v in series):
            settings["par."+tag] = series[0]
            continue
        nodes = [f"{tag}{i}" for i in range(len(series))]
        settings.update({"par."+key: v for key, v in zip(nodes, series)})
        expr = nodes[-1]
        for i in reversed(range(len(knots))):
            val = nodes[i]
            if profile.interpolation == "linear" and i:
                a, b = knots[i-1:i+1]
                prior = nodes[i-1]
                val = f"{prior}+({val}-{prior})*(({coord}-{a})/({b}-{a}))"
            expr = f"if({coord}<{knots[i]},{val},{expr})"
        settings["var."+tag] = expr
    settings.update(density="msgasn*1", flow=",".join(f"msgasv{a}*1[m/s]" for a in "xyz"))


def _mesh_inputs(domain, accuracy):
    base, local = accuracy.volume_limits(domain)
    # One expression prevents a later overlapping Size selection from relaxing a finer one.
    finest = min([base, *(h for box, h in local)])
    # SizeExpression samples the entire domain. Bound that auxiliary grid, not
    # the requested tetrahedron size. Pad by one actual cell on every face so
    # all corners interpolating a point inside a target see its finer value.
    span = np.subtract(domain.high_m, domain.low_m)
    cell = max(finest/2, float(np.mean(span))/128)
    regions, terms = [], []
    for box, h in local:
        regions.append(",".join(map(str, (*box.low_m, *box.high_m))))
        tests = [f"({a-cell}[m]<={axis}&&{axis}<={b+cell}[m])"
                 for axis, a, b in zip("xyz", box.low_m, box.high_m)]
        terms.append(f"if({'&&'.join(tests)},{h}[m],{base}[m])")
    if not terms:
        terms.append(f"{base}[m]")
    while len(terms) > 1:
        terms = [f"min({a},{b})" for a, b in zip(terms[::2], terms[1::2])] + terms[len(terms)//2*2:]
    return dict(mesh_expr=terms[0], mesh_cell=cell, mesh_min_cap=finest, mesh_regions=";".join(regions))


def _probe_list(probes_m, lo, hi):
    probes = array64(probes_m)
    if (probes.ndim != 2 or not len(probes) or probes.shape[1] != 3
            or not (np.all(lo < probes) and np.all(probes < hi))):
        raise ValueError("Specify 3D probes inside the domain")
    return ";".join(",".join(map(str, row)) for row in probes.tolist())


def _check_births(geometry, source, rows=slice(None)):
    """Reject only proven interiors. A bounding box can enclose a hole."""
    positions = source.position_m[rows]
    for instance, electrode in members(geometry):
        body = electrode.body
        try:
            inside = body.contains(positions)
        except KernelRequired:
            continue
        if np.any(inside):
            pid = source.particle_id[rows][np.argmax(inside)]
            raise ValueError(f"Particle {pid} born inside {physical_name((instance, body.name))}")


def _inputs(geometry, drives, source, bounds_m, mesh_level, probes_m, times_s, max_step_s, *,
            accuracy=None, ideal_grids=(),
            shape=None, elastic: ElasticBath | None = None, collision_argument=None,
            record_collision_times=False, max_particle_step_s=None, axial_half_turn=False,
            recover_field=False, magnetic_field=None, particle_times_s=()):
    grids = grid_members(ideal_grids)
    nodes, definition = _nodes(geometry, grids, shape)
    settings = _drive_inputs(nodes, drives, source, times_s, max_step_s, magnetic_field,
                             max_particle_step_s=max_particle_step_s)
    lo, hi = _domain(settings, geometry, grids, nodes, definition, bounds_m, mesh_level, accuracy, probes_m, shape)
    if not np.all((lo < source.position_m) & (source.position_m < hi)):
        raise ValueError("Births must lie inside domain")
    _check_births(geometry, source)
    # Passive probes must not change the stored field that drives other particles.
    frames = array64(particle_times_s)
    grid = np.fromstring(settings["times"], sep=" ")
    if frames.ndim != 1 or np.any(np.diff(frames) <= 0) or np.any((frames < 0) | (frames > grid[-1])):
        raise ValueError("Particle observations must increase within the study interval")
    starts = np.fromstring(settings["release_times"], sep=",")
    merged = np.union1d(grid, np.union1d(starts, frames))
    if len(merged) > len(grid):
        epoch = float(source.time_s.min())
        if np.any(np.diff(merged) <= 4*np.spacing(max(abs(epoch), abs(epoch+grid[-1]), grid[-1]))):
            raise ValueError("Clock precision cannot resolve releases, particle and field frames")
        settings["particle_times"] = " ".join(map(str, merged.tolist()))
    recover = boolean(recover_field)
    if grids and (recover or axial_half_turn):
        raise ValueError("Field recovery across an ideal grid can smooth a physical jump")
    if boolean(axial_half_turn):
        require_axial_half_turn(geometry, center_xy_m=lo[:2]+(hi[:2]-lo[:2])/2)
        settings["half_turn"] = "z"
    elif recover:
        settings["recover"] = "ppr"
    if collision_argument is not None:
        if elastic is None or not 0 <= integer(collision_argument) < 2**31:
            raise ValueError("Collision random parameter requires elastic gas and nonnegative signed int32")
        settings["par.ms_collision_i"] = int(collision_argument)
    if boolean(record_collision_times):
        if elastic is None:
            raise ValueError("Recording collision times requires elastic gas")
        settings["collision_clock"] = "last"
    if elastic is not None:
        if type(elastic) is not ElasticBath:
            raise ValueError("Specify native elastic gas")
        # A step-based collision detector cannot realize multiple events in one step.
        elapsed = source.time_s - source.time_s.min()
        for rate, start in zip(elastic.birth_rates_s_inv(source), elapsed, strict=True):
            if rate*min(settings["step"], times_s[-1]-start) >= 1:
                raise ValueError("Reduce particle step well below the mean free time at release")
        gas = elastic.states[0]
        settings.update(gas_name=json.dumps(gas.species.kind)[1:-1],
                        gas_model=json.dumps(elastic.channel.model)[1:-1],
                        density=gas.density_m3, molar=gas.species.mass_kg*AVOGADRO_MOL_INV,
                        temperature=gas.temperature_k, area=elastic.channel.area_m2,
                        flow=",".join(f"{v}[m/s]" for v in gas.velocity_m_s))
        if len(elastic.states) > 1:
            _gas_profile(settings, elastic.gas)
    return settings


def _nodes(geometry, grids, shape):
    groups = potential_groups(members(geometry), grids)
    definition = definition_signature((geometry, grids))
    if shape is not None and (shape["definition"] != definition or int(shape["grids"]) != len(grids)):
        raise ValueError("Built solids or ideal grids differ from the installed geometry")
    return {k: f"group{i}" for i, k in enumerate(groups)}, definition


def _domain(settings, geometry, grids, nodes, definition, bounds_m, mesh_level, accuracy, probes_m, shape):
    bodies = members(geometry)
    bounds = array64(bounds_m)
    if ((mesh_level is None) == (accuracy is None)
            or accuracy is not None and type(accuracy) is not FieldAccuracy):
        raise ValueError("Choose either mesh level or spatial accuracy")
    level = None if mesh_level is None else integer(mesh_level)
    if bounds.shape != (2, 3) or np.any(bounds[0] >= bounds[1]) or level is not None and not 1 <= level <= 9:
        raise ValueError("Specify vacuum corners and mesh level")
    lo, hi = bounds
    # Use the verified build reference for non-analytic solids, never the kernel's display box.
    boxes = []
    for i, (_, e) in enumerate(bodies):
        measured = shape.get(f"b{i}.bounds") if shape is not None else None
        box = (e.body.bounds_m if measured is None else
               array64([float(x) for x in measured.split()]).reshape(3, 2).T)
        if np.any(box[0] >= box[1]):
            raise ValueError("Invalid solid bounds")
        boxes.append(box)
    # A translationally invariant section can span two opposite insulating faces.
    # Never clip metal or accept a lone contact with an outer wall.
    low, high = np.moveaxis(np.asarray(boxes), 1, 0)
    span = (low == lo) & (high == hi)
    if (not np.all(((lo < low) & (high < hi)) | span)
            or np.any(span != span[0]) or span[0].sum() > 1):
        raise ValueError("Electrodes must lie inside domain or share one full electrode span")
    settings.update(_mesh_inputs(Extent(lo, hi), accuracy) if level is None else {"mesh": level})
    settings.update(definition=definition, bodies=len(bodies),
                    probes=_probe_list(probes_m, lo, hi),
                    origin=",".join(map(str, lo.tolist())), size=",".join(map(str, (hi-lo).tolist())))
    if any(len(e.terminals) > 1 for _, e in bodies):
        # Distinct driven terminals can share a single spatial boundary.
        values = {key: settings.pop(tag) for key, tag in nodes.items()}
        for tag in nodes.values():
            del settings["label."+tag]
        nodes = {}
        for inst, e in bodies:
            if len(e.terminals) == 1:
                nodes.setdefault((inst, e.group), f"group{len(nodes)}")
            else:
                tag = f"group{len(nodes)}"
                nodes[inst, e.group, e.body.name] = tag
                settings[tag] = boundary_expression(e, *(values[inst, k] for k in e.terminals))
                settings["label."+tag] = physical_name((inst, e.body.name))+" ("+" to ".join(e.terminals)+")"
        for g in grids:
            nodes.setdefault((g.plane.instance, g.group), f"group{len(nodes)}")
        for key, tag in nodes.items():
            if len(key) == 2:
                settings[tag], settings["label."+tag] = values[key], key
        settings["count"] = len(nodes)
    for i, (inst, e) in enumerate(bodies):
        key = (inst, e.group) if len(e.terminals) == 1 else (inst, e.group, e.body.name)
        settings[f"body{i}"] = nodes[key]
        settings[f"wall{i}"] = inst+"/"+e.body.name
    if grids:
        settings["grids"] = len(grids)
        settings["grid_render_rtol"] = GRID_RENDER_RTOL
    for i, surface in enumerate(grids):
        low, high = surface.bounds_m
        if not np.all((lo < low) & (high < hi)):
            raise ValueError("Ideal grid must be strictly inside the vacuum box")
        settings[f"grid{i}"] = nodes[surface.plane.instance, surface.group]
        settings[f"label.grid{i}"] = surface.plane.key
        if shape is not None:
            settings[f"area.grid{i}"] = real64(float(shape[f"g{i}.area"]))
    return lo, hi


def static_samples(work):
    """Read a published stationary solution or a new probe extraction in SI."""
    work = Path(work)
    return _static_samples(work, _settings(work, "static-solve", "static-read"))


def _static_samples(work, cfg):
    data = json.loads((work/"static.json").read_text(encoding="ascii"))
    points = np.array([row.split(",") for row in cfg["probes"].split(";")], dtype=float)
    sample = array64(data["field"])
    if sample.shape != (4, 1, len(points)):
        raise ValueError("Incomplete electrostatic samples")
    return immutable(points), immutable(sample[0, 0]), immutable(sample[1:, 0].T)


def solve_static(scope, bin_dir, version, geometry_work, geometry, voltages_v, *,
                 bounds_m, probes_m, mesh_level=None, accuracy=None, ideal_grids=()):
    """Independent electrode voltages, insulating outer box, no particle physics."""
    work = Path(geometry_work)
    grids = grid_members(ideal_grids)
    shape = _settings(work, "geometry-build")
    nodes, definition = _nodes(geometry, grids, shape)
    if voltages_v.keys() != nodes.keys():
        raise ValueError("Specify every installed potential explicitly")
    cfg = dict(count=len(nodes))
    for key, tag in nodes.items():
        cfg[tag], cfg["label."+tag] = f"{real64(voltages_v[key])}[V]", key
    _domain(cfg, geometry, grids, nodes, definition, bounds_m, mesh_level, accuracy, probes_m, shape)
    return _run_drive(scope, bin_dir, version, cfg, work/"geometry.mph", "static-solve",
                      lambda w: _static_samples(w, cfg))


def _reprobe(cfg, probes_m):
    if probes_m is not None:
        lo = np.fromstring(cfg["origin"], sep=",")
        cfg["probes"] = _probe_list(probes_m, lo, lo + np.fromstring(cfg["size"], sep=","))


def read_static(scope, bin_dir, version, work, *, probes_m=None):
    """Reopen and verify the saved model without running a study."""
    work = Path(work)
    cfg = _settings(work, "static-solve")
    _reprobe(cfg, probes_m)
    return _run_drive(scope, bin_dir, version, cfg, work/"static.mph", "static-read",
                      lambda w: _static_samples(w, cfg))


def solve_electrodes(scope, bin_dir, version, geometry_work, geometry, drives, source, *,
                     bounds_m, mesh_level=None, accuracy=None, probes_m, times_s, max_step_s, elastic: ElasticBath | None = None,
                     collision_argument: int | None = None, record_collision_times=False,
                     max_particle_step_s=None, particle_times_s=(), axial_half_turn=False, recover_field=False,
                     magnetic_field=None, ideal_grids=(), trial=None):
    """Extra particle output times are relative to first birth. Half-turn projection includes PPR."""
    work = Path(geometry_work)
    cfg = _inputs(geometry, drives, source, bounds_m, mesh_level, probes_m, times_s, max_step_s,
                  shape=_settings(work, "geometry-build"), ideal_grids=ideal_grids,
                  accuracy=accuracy, elastic=elastic, collision_argument=collision_argument,
                  record_collision_times=record_collision_times,
                  max_particle_step_s=max_particle_step_s, axial_half_turn=axial_half_turn,
                  recover_field=recover_field, magnetic_field=magnetic_field, particle_times_s=particle_times_s)
    return _run_drive(scope, bin_dir, version, cfg, work/"geometry.mph", "electrode-solve",
                      lambda w: _result(w, cfg, source, trial=trial))


def solve_saved_mesh(scope, bin_dir, version, work, source, *, linear_solver, trial=None):
    """Recompute fields and particles on a copy of the exact tetrahedral mesh."""
    if linear_solver not in ("pardiso", "mumps"):
        raise ValueError("Select the direct field solver explicitly")
    work = Path(work)
    cfg = _bound(work, source)
    if "particle_only" in cfg:
        raise ValueError("Reuse the original field producer for a new mesh solve")
    cfg["mesh_solver"] = linear_solver
    return _run_drive(scope, bin_dir, version, cfg, work/"drive.mph", "electrode-solve",
                      lambda w: _result(w, cfg, source, trial=trial))


MOTION_FILES = ("input.properties", "drive.json")
FIELD_FILES = (*MOTION_FILES, "drive.mph")


def saved_field_inputs(work, original, source, *, geometry=None, ideal_grids=()):
    """Check the stored field and verify new birth positions against its installed solids."""
    work = Path(work)
    cfg = _bound(work, original)
    epoch, order, offsets = _release_order(source)
    table = _birth_table(source, order, offsets)
    lo = np.fromstring(cfg["origin"], sep=",")
    hi = lo + np.fromstring(cfg["size"], sep=",")
    if ("particle_only" in cfg or "density" in cfg or source.species != original.species or epoch != original.time_s.min()
            or table["release_times"] != cfg["release_times"]
            or not np.all((lo < source.position_m) & (source.position_m < hi))):
        raise ValueError("Reuse requires the original species, release clock and collision-free domain")
    if not np.array_equal(source.position_m, original.position_m):
        known = set(map(tuple, original.position_m))
        added = [i for i, p in enumerate(source.position_m) if tuple(p) not in known]
        if added:
            if geometry is None or definition_signature((geometry, grid_members(ideal_grids))) != cfg["definition"]:
                raise ValueError("New birth positions require the original electrode geometry and ideal grids")
            _check_births(geometry, source, added)
    previous = json.loads((work/"drive.json").read_text(encoding="ascii"))
    _read_arrays(previous, cfg, len(cfg["probes"].split(";")))
    if not (work/"drive.mph").is_file() or (work/"drive.mph.lock").exists():
        raise ValueError("Missing or locked original field model")
    # Only the stored field and selections are shared. Do not reconstruct the old particle tracks.
    baseline = {k: previous[k] for k in ("field_time_s", "field", "faces", "mesh_edges_m")}
    cfg.update(table, particle_only="on")
    return cfg, baseline


def trace_saved_field(scope, bin_dir, version, work, original, source, *, geometry=None, ideal_grids=(), trial=None):
    """Replace only deterministic release rows on an unchanged stored field and experiment clock."""
    work = Path(work)
    cfg, baseline = saved_field_inputs(work, original, source, geometry=geometry, ideal_grids=ideal_grids)

    def check(w):
        data = json.loads((w/"drive.json").read_text(encoding="ascii"))
        if any(data[k] != v for k, v in baseline.items()):
            raise ValueError("Stored field, force or boundary identity changed during particle solve")
        return _result(w, cfg, source, trial=trial, data=data)

    return _run_drive(scope, bin_dir, version, cfg, work/"drive.mph", "electrode-solve", check)


def _columns(field):
    field = immutable(field)
    raw = np.moveaxis(field[1:4], 0, -1)
    recovered = np.moveaxis(field[4:7], 0, -1) if len(field) > 4 else None
    force = raw if recovered is None else recovered
    if len(field) == 10:
        force = np.moveaxis(field[7:], 0, -1)
    return field[0], raw, force, recovered


def _stored_field(work, cfg):
    data = json.loads((work/"drive.json").read_text(encoding="ascii"))
    probes = np.array([s.split(",") for s in cfg["probes"].split(";")], dtype=float)
    _reprobe(cfg, probes)
    field = _field_values(data, cfg, len(probes))
    clock = cfg["var.ms_t"]
    if not clock.startswith("t/1[s]+(") or not clock.endswith(")"):
        raise ValueError("Unknown experiment clock")
    times = np.asarray(data["field_time_s"]) + real64(float(clock.removeprefix("t/1[s]+(")[:-1]))
    if np.any(np.diff(times) <= 0) or not np.isfinite(times).all():
        raise ValueError("Experiment clock cannot resolve the native field samples")
    return StoredField(immutable(times), immutable(probes), *_columns(field))


def stored_field(work):
    """Read recorded field observations without opening the model or requiring a particle population."""
    work = Path(work)
    return _stored_field(work, _settings(work, "field-read", "electrode-solve", "electrode-read"))


def read_stored_field(scope, bin_dir, version, work, *, model=None, probes_m=None):
    """Sample fdata/sol2 of one explicit electrode model. No particle evaluation or study run."""
    work = Path(work)
    cfg = _settings(work, "electrode-solve")
    _reprobe(cfg, probes_m)
    path = work/"drive.mph" if model is None else Path(model)
    return _run_drive(scope, bin_dir, version, cfg, path, "field-read", lambda w: _stored_field(w, cfg))


def read_electrodes(scope, bin_dir, version, work, source, *, probes_m=None, trial=None):
    """Re-sample a saved solution at original or explicit locations. Never solve."""
    work = Path(work)
    cfg = _bound(work, source)
    _reprobe(cfg, probes_m)
    return _run_drive(scope, bin_dir, version, cfg, work/"drive.mph", "electrode-read",
                      lambda w: _result(w, cfg, source, trial=trial))


def _bound(work, source, *alternatives):
    cfg = _settings(work, "electrode-solve", *alternatives)
    if cfg["birth_digest"] != source.birth_digest:
        raise ValueError("Release and solid tracking mismatch")
    return cfg


def electrode_result(work, source, *, trial=None):
    """Read the recorded arrays from a solve or a re-opened solution, without COMSOL."""
    work = Path(work)
    return _result(work, _bound(work, source, "electrode-read"), source, trial=trial)


# These crossings use requested output frames and their own interpolation intervals.
EXTRACTION_METHOD = "comsol_output_frame_linear_v1"


def read_trajectories(work, source, *, trial):
    result = electrode_result(work, source, trial=trial)
    if result.tracks is None:
        raise ValueError("Cannot interpolate crossings across unrecorded collision events")
    return result


def require_tracks(work, source, tracks, *, trial):
    if (type(tracks) is not ElectrodeResult or tracks.tracks is None
            or tracks.work != Path(work).absolute() or tracks.work.name != trial):
        raise ValueError("Require collision-free COMSOL frames for the selected trial")
    MotionOrigin(source, trial).require_same(tracks.origin)


def _result(work, cfg, source, *, trial=None, data=None):
    if data is None:
        data = json.loads((work/"drive.json").read_text(encoding="ascii"))
    probes = np.array([s.split(",") for s in cfg["probes"].split(";")], dtype=float)
    t, field, rows = _read_arrays(data, cfg, len(probes))
    count = int(cfg["bodies"])
    walls = tuple(WallBinding(f"impact{i}", tuple(faces), "Freeze",
                              "electrode" if i < count else "outer",
                              tuple(cfg[f"wall{i}"].rsplit("/", 1)) if i < count else ("vacuum", "outer"))
                  for i, faces in enumerate(data["faces"][:count+1]))
    grids = tuple(map(_ids, data["faces"][count+1:]))
    if len(grids) != int(cfg.get("grids", 0)):
        raise ValueError("Missing or invalid ideal grid selection")
    gas = "density" in cfg
    clock = "collision_clock" in cfg
    faces = [f for wall in walls for f in wall.faces] + [f for ids in grids for f in ids]
    if (len(walls) != count+1 or len(walls[-1].faces) != 6 or len(faces) != len(set(faces))
            or (clock and not gas) or rows.shape != (14 + gas + clock, len(source.particle_id), len(t))):
        raise ValueError("Solid walls, particles or time count mismatch")
    epoch, order, offsets = _release_order(source)
    # Bind native slots using both the table order and the actual cpt.rti, never a row guess.
    first = np.searchsorted(t, offsets)
    if np.any(first >= len(t)) or not np.array_equal(t[first], offsets):
        raise ValueError("COMSOL release times differ from population")
    # Bind the original absolute times to the verified native frames for fields and all tracks.
    absolute = t+epoch
    absolute[first] = source.time_s[order]
    if np.any(np.diff(absolute) <= 0):
        raise ValueError("Experiment clock cannot resolve the native samples")
    slots = np.arange(len(order))
    born = rows[:, slots, first].T
    _check_birth(born[np.argsort(order)], source)
    # Only the solid and outer walls freeze particles. Pass-through faces leave no terminal record.
    lost = order[rows[7, :, -1] == 4]
    if lost.size:
        raise ValueError(f"Unexpected disappearance without a Disappear wall (cpt.fs=4), "
                         f"particle IDs {source.particle_id[lost].tolist()}. Check solver and wall evidence.")
    tracks = [None]*len(order)
    origin = MotionOrigin(source, trial)
    for slot, i in enumerate(order):
        pid = source.particle_id[i]
        start = first[slot]
        if not np.isnan(rows[1:7, slot, :start]).all():
            raise ValueError(f"COMSOL particle {pid} has state before birth")
        row = rows[:, slot, start:]
        if not np.all(row[0] == slot+1) or not np.allclose(row[13], offsets[slot], rtol=2e-14, atol=0):
            raise ValueError("Native pidx or release time violates birth order")
        if not np.isfinite(row).all():
            raise ValueError("Missing particle data after birth")
        if np.any(row[9:11] != row[9:11, :1]):
            raise ValueError(f"COMSOL particle {pid} changed mass or charge after birth")
        # cpt.fs is the final status even on earlier frames. Trim the frozen tail at cpt.st.
        if row[7, -1] not in (1, 2):
            raise ValueError("Expected in-flight or frozen particle")
        end = _end(pid, row[:13, -1].tolist(), walls, epoch, offsets[slot], t[-1], None, complete=True)
        if row[7, -1] == 2 and not end.boundary:
            raise ValueError("Missing wall evidence for frozen particle")
        times = absolute[start:]
        keep = times < end.stop_s
        states = np.c_[row[1:7, keep], row[1:7, -1]].T
        stamps = np.r_[times[keep], end.stop_s]
        if gas:
            counts = row[14]
            if (counts[0] != 0 or np.any(np.diff(counts) < 0) or np.any(counts != np.floor(counts))
                    or counts[-1] > 2**53 or np.any(counts[times >= end.stop_s] != counts[-1])):
                raise ValueError("Invalid COMSOL collision count")
            last = None
            if clock:
                # The native clock is updated at the start of the collision step.
                values = row[15]
                changed = np.diff(counts) > 0
                at = values[1:][changed] + epoch
                if (values[0] != 0 or np.any(np.diff(values)[~changed] != 0)
                        or np.any(at < times[:-1][changed]) or np.any(at > times[1:][changed])
                        or np.any(at > end.stop_s) or np.any(np.diff(at) <= 0)):
                    raise ValueError("Collision time inconsistent with frame, termination or count")
                last = np.where(counts > 0, values + epoch, np.nan)
                last = immutable(np.r_[last[keep], last[-1]])
            tracks[i] = CollisionSamples(immutable(stamps), immutable(states[:, :3]), immutable(states[:, 3:]),
                                         immutable(np.r_[counts[keep], counts[-1]].astype(np.int64)), end, last)
        else:
            tracks[i] = SampledTrack(stamps, states[:, :3], states[:, 3:], end, origin=origin)
    mesh = tuple((integer(n), real64(h)) for n, h in data.get("mesh_edges_m", ()))
    if "mesh_expr" in cfg and (len(mesh) != 1+len(list(filter(None, cfg["mesh_regions"].split(";"))))
                               or any(n <= 0 or h <= 0 for n, h in mesh)):
        raise ValueError("Missing global or local mesh evidence")
    field_times = np.asarray(data["field_time_s"])
    if not np.isin(field_times, t).all():
        raise ValueError("Particle clock must include every field frame")
    return ElectrodeResult(immutable(absolute[np.searchsorted(t, field_times)]), immutable(probes), *_columns(field),
                           work.absolute(), source, immutable(absolute), walls,
                           None if gas else tuple(tracks), tuple(tracks) if gas else None, mesh, origin, grids)
