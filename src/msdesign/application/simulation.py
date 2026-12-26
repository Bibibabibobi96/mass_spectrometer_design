"""One study on an installed design. No user interface, file ownership or native scheduler."""

from dataclasses import asdict, replace

import numpy as np

from ..analysis.beam.passage import arrival_outcomes
from ..analysis.beam.population import occupancy
from ..analysis.statistics import moments
from ..assemblies.assembly import as_assembly
from ..assemblies.designs.coaxial_oa_tof.instrument import OperatingPoint
from ..components.ion_processor.capture import quench_candidates
from ..compute.replay import ReplayBasis, ReplayPass, replay
from ..fields.drive import PulseDrive, RFDrive, StaticDrive
from ..fields.electric import AxialVoltages, UniformField
from ..fields.gas import AxialGas, GasField
from ..fields.query import measure
from ..fields.samples import FieldSample, FieldStatus
from ..fields.timing import Action, Control, Timing, Trigger
from ..geometry.electrodes import physical_name, potential_groups
from ..geometry.shapes import ObservationPlane
from ..particles.distributions import directions, disk, uniform
from ..particles.release import ParticleRelease
from ..particles.sampling import uniforms
from ..physics.collisions.rates import Channel
from ..physics.gas import Gas
from ..physics.kinematics import kinetic_energy_j, speed_m_s
from ..physics.quantities import array64, integer, real64, vector
from ..physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C, Species, electron, ion
from ..tracing import trace_field
from ..tracing.boundaries import Limit, Wall
from ..tracing.collisions import Collisions
from ..tracing.motion import PrefixCheck
from ..tracing.snapshots import Snapshots
from ..tracing.terminal import BoundaryKind
from .magnetics import field_map, magnetic_field


def births(source):
    """Uniform full widths in the lab box or a circular face normal to the emission axis."""
    species = ion(source.mass_u, source.charge_e)
    if source.species_name == "electron":
        species = electron()
        if source.mass_u != species.mass_kg/ATOMIC_MASS_KG or source.charge_e != -1:
            raise ValueError("An electron requires the electron mass in u and charge -1")
    elif source.species_name != species.kind:
        species = Species(source.species_name, species.mass_kg, species.charge_c)
    if source.shape == "table":
        if not source.rows or any(len(row) != 9 for row in source.rows):
            raise ValueError("Each birth needs ID, weight, time, position xyz and velocity xyz")
        ids = [row[0] for row in source.rows]
        data = array64([row[1:] for row in source.rows])
        weights, times, positions, velocities = data[:, 0], data[:, 1], data[:, 2:5], data[:, 5:]
    else:
        count = integer(source.count)
        if count < 1 or source.spread_ev < 0 or source.pulse_s < 0 or source.energy_ev < source.spread_ev:
            raise ValueError("Check count, pulse duration and energy range (centre ± half spread)")
        ids = np.arange(1, count + 1, dtype=np.int64)
        u = uniforms(ids, 7, seed=source.seed, sample_group="source", process="release")
        frame = ObservationPlane("Source", (0., 0., 0.), normal=source.direction).placement
        width = np.asarray(vector(source.extent_m, 3))
        if source.shape == "box":
            positions = uniform(u[:, :3], -width/2, width/2)
        elif source.shape == "disk" and width[0] == width[1] and width[2] == 0:
            positions = frame.position(np.c_[disk(u[:, :2], width[0]/2), np.zeros(count)])
        else:
            raise ValueError("A disk requires two equal diameters and zero thickness")
        unit = directions(u[:, 3:5], half_angle_rad=source.half_angle_rad)
        energies = source.energy_ev + uniform(u[:, 5], -source.spread_ev, source.spread_ev)
        velocities = frame.vector(unit) * speed_m_s(species, energies * ELEMENTARY_CHARGE_C)[:, None]
        times = real64(source.birth_s) + uniform(u[:, 6], 0., source.pulse_s)
        weights = np.full(count, real64(source.weight))
        if source.rotation:
            from ..geometry.placement import Placement
            axes = Placement(source.rotation)
            positions = axes.vector(positions)
            velocities = axes.vector(velocities)
        positions += vector(source.center_m, 3)
    if not np.any(weights > 0):
        raise ValueError("A study needs a positive total birth weight")
    basis = source.weight_basis or ("specified per birth" if source.weight_kind == "count" else None)
    release = ParticleRelease(species, ids, weights, times, positions, velocities, cohort=source.cohort or None,
                              state_kind=source.state_kind, weight_kind=source.weight_kind, weight_basis=basis)
    for key in ("launch_digest", "product_digest"):
        if key in source.origin and release.birth_digest != source.origin[key]:
            raise ValueError("The birth table differs from its recorded population")
    return release


def _bath(settings, source):
    if settings.kind == "vacuum":
        return None, None
    target = Species(settings.species, settings.mass_u * ATOMIC_MASS_KG, 0.)
    if settings.kind == "uniform":
        gas = Gas.ideal(target, settings.pressure_pa, settings.temperature_k, settings.velocity_m_s)
    else:
        states = tuple(Gas.ideal(target, p, settings.temperature_k, v)
                       for p, v in zip(settings.pressures_pa, settings.velocities_m_s, strict=True))
        gas = AxialGas(settings.axis, settings.knots_m, states, settings.kind)
    if source is None:
        return gas, None
    return gas, Channel("isotropic-constant", source.species, target, "elastic", settings.cross_section_m2)


def _axial(study, drives):
    if drives is None or set(study.axial_groups) != {physical_name(k) for k in drives.groups}:
        raise ValueError("List every installed potential group at its axial position")
    # Preserve the physical wiring, including offsets, reverse leads and shared supplies.
    boundary = {}
    for key in drives.groups:
        table = drives.for_groups((key,))
        pulses = [d for d in table.channels.values() if not isinstance(d, StaticDrive)]
        if not pulses:
            drive = StaticDrive(table.voltages_v(0.)[key])
        else:
            if len(pulses) != 1 or not isinstance(pulses[0], PulseDrive):
                raise ValueError(f"{physical_name(key)} requires DC or one rectangular input in axial mode")
            pulse = pulses[0]
            bias = table.voltages_v(np.nextafter(pulse.start_s, -np.inf))[key]
            drive = PulseDrive(table.voltages_v(pulse.start_s)[key] - bias, pulse.start_s, pulse.stop_s,
                               bias, pulse.period_s, pulse.count)
        boundary[physical_name(key)] = drive
    return AxialVoltages(study.axial_z_m, tuple(boundary[k] for k in study.axial_groups))


def _electric(design, study, drives):
    if study.electric == "uniform":
        return UniformField(FieldSample(FieldStatus.VALID, electric_v_m=study.electric_v_m))
    if study.electric == "map":
        return field_map(**study.electric_map)
    if study.electric == "axial":
        return _axial(study, drives)
    if study.electric == "coaxial":
        return OperatingPoint(design, drives).axial_inputs()["field"]
    raise ValueError("Electrode geometry requires a native field calculation")


def _probes(study, electric, magnetic, gas):
    points = array64(study.points_m)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Specify at least one xyz probe in metres")
    result = dict(points_m=points, field_time_s=np.array([real64(study.time_s)]))
    for provider, name in ((electric, "electric_v_m"), (magnetic, "magnetic_t")):
        if provider is not None:
            reading = measure(provider, points, study.time_s, quantity=name, condition="study")
            result[name] = reading.values[None]
            result[name + "_status"] = reading.status[None]
            if isinstance(provider, AxialVoltages):
                result["potential_v"] = np.array([[provider.potential_v(p, study.time_s) if valid else np.nan
                                                  for p, valid in zip(points, reading.valid, strict=True)]])
    if gas is not None:
        gases = [gas.sample(p, study.time_s).gases[0] for p in points]
        result.update(density_m3=np.array([g.density_m3 for g in gases]),
                      temperature_k=np.array([g.temperature_k for g in gases]),
                      flow_m_s=np.array([g.velocity_m_s for g in gases]))
    return result


def _reference(design, drives, study, source, planes, *, magnetic_field, gas, channel):
    electric = _electric(design, study, drives)
    result = dict(field_model="Ideal axial gaps without fringing" if isinstance(electric, AxialVoltages) else
                  "Prescribed electric field. Electrode voltages are not applied.")
    if study.points_m or source is None:
        result.update(_probes(study, electric, magnetic_field, gas))
    if source is None:
        return result
    walls = []
    if design is not None:
        design = as_assembly(design)
        for instance, body in design.body_members:
            kind = BoundaryKind.WALL if (instance, body.name) in design.mechanical_keys else BoundaryKind.ELECTRODE
            walls.extend(Wall.on_body(instance, body, kind=kind, action="absorb"))
    if isinstance(electric, AxialVoltages):
        left, right = electric.edges_m[[0, -1]]
        walls.extend((Limit(ObservationPlane("Low", (0., 0., left), normal=(0., 0., -1.))),
                      Limit(ObservationPlane.axial("High", right))))
    collisions = None
    if gas is not None:
        collisions = Collisions(gas, (channel,), seed=study.gas.seed, sample_group=study.gas.sample_group, record=True)
    stop = min(source.time_s) + study.duration_s
    times = {pid: np.linspace(t, stop, integer(study.samples)) for pid, t in
             zip(source.particle_id, source.time_s, strict=True)}
    # Use the actual requested clock grid. Rounding the nominal interval can split a continuous trace.
    result["track_gap_s"] = max(float(np.diff(t).max()) for t in times.values())
    trace = trace_field(source, electric, magnetic_field=magnetic_field, planes=planes, stop_s=stop,
                        sample_times_s=times, max_step_s=study.max_step_s, boundaries=walls, collisions=collisions)
    if trace.collisions is not None:
        events = trace.collisions.events
        result.update(collision_id=np.array([e.particle_id for e in events], dtype=np.int64),
                      collision_time_s=np.array([e.time_s for e in events]),
                      collision_position_m=np.array([e.position_m for e in events]).reshape(-1, 3))
    return dict(result, observation=trace.observation, tracks=trace.tracks, history=trace.collisions)


def observation_plane(study):
    p = study.plane
    if p.direction not in (-1, 1):
        raise ValueError("Choose the positive or negative normal crossing")
    if p.follows_aperture:
        raise ValueError("Resolve the bound aperture before tracing")
    return ObservationPlane(p.name, p.center_m, normal=p.normal, radius_m=p.radius_m,
                            inner_radius_m=p.inner_radius_m, half_widths_m=p.half_widths_m, width_axis=p.width_axis)


def _arrivals(observation, study):
    observation.require_recorded_window()
    return observation.select(plane=observation_plane(study), direction=study.plane.direction, crossing=1)


def summarize(raw, study, *, grids=()):
    """Flatten the scientific records for the result archive. Never join on row number."""
    result = {k: v for k, v in raw.items() if k not in ("observation", "tracks", "history")}
    obs, tracks = raw["observation"], raw["tracks"]
    if obs.origin is not None and obs.origin.trial:
        result["motion_trial"] = obs.origin.trial
    source = obs.source
    hits = _arrivals(obs, study)
    plane = observation_plane(study)
    totals = arrival_outcomes(hits).totals()
    if not totals.population.weight:
        raise ValueError("Transmission undefined for empty or zero-weight population")
    observed, possible = totals.bounds
    metrics = dict(launched=len(source.particle_id), hits=len(hits.particle_id),
                   transmission=observed, final_transmission_upper=possible)
    # A deadline closes the recorded window, not necessarily the physical flight.
    if not (totals.pending.weight or totals.missing.weight):
        metrics["final_transmission"] = observed
    weights = source.weight[hits.parent_rows]
    if np.any(weights > 0):
        xy = plane.placement.local_position(hits.position_m)[:, :2]
        energy = kinetic_energy_j(source.species, hits.velocity_m_s[weights > 0])/ELEMENTARY_CHARGE_C
        metrics.update(mean_time_s=float(moments(hits.time_s, weights=weights).mean[0]),
                       time_span_s=float(np.ptp(hits.time_s[weights > 0])),
                       energy_span_ev=float(np.ptp(energy)),
                       rms_radius_m=float(np.linalg.norm(moments(xy, weights=weights).rms)))
    if "collision_id" in result:
        metrics["collisions"] = len(result["collision_id"])
    events = slice(None) if len(obs.planes) == 1 else obs.plane_index == hits.selected_plane
    if grids:
        if obs.planes != (plane, *(g.plane for g in grids)):
            raise ValueError("Missing installed grid observations")
        rows = ~events
        indices = obs.plane_index[rows]-1
        result.update(grid_name=np.asarray([physical_name(g.plane.key) for g in grids])[indices],
                      grid_group=np.asarray([physical_name((g.plane.instance, g.group)) for g in grids])[indices],
                      grid_id=obs.particle_id[rows], grid_time_s=obs.time_s[rows],
                      grid_position_m=obs.position_m[rows], grid_velocity_m_s=obs.velocity_m_s[rows],
                      grid_direction=obs.direction[rows], grid_crossing=obs.crossing[rows])
        metrics["grid_crossings"] = len(indices)
    result.update(metrics=metrics, method=obs.method, birth_id=source.particle_id, weight=source.weight,
                  duration_s=study.duration_s, event_complete=obs.unfiltered_two_way and obs.complete,
                  mass_kg=source.species.mass_kg, charge_c=source.species.charge_c, species_name=source.species.kind,
                  cohort=source.cohort, weight_basis=source.weight_basis, birth_digest=source.birth_digest,
                  hit_plane=asdict(study.plane), state_kind=source.state_kind,
                  weight_kind=source.weight_kind, birth_time_s=source.time_s, birth_position_m=source.position_m,
                  birth_velocity_m_s=source.velocity_m_s, hit_id=hits.particle_id, hit_time_s=hits.time_s,
                  hit_position_m=hits.position_m, hit_velocity_m_s=hits.velocity_m_s,
                  hit_direction=hits.direction, hit_surface=plane.name, event_id=obs.particle_id[events],
                  event_time_s=obs.time_s[events], event_position_m=obs.position_m[events],
                  event_velocity_m_s=obs.velocity_m_s[events], event_direction=obs.direction[events],
                  event_crossing=obs.crossing[events],
                  end_time_s=np.array([e.stop_s for e in obs.ends], dtype=float),
                  end_status=np.array([e.status.value for e in obs.ends]),
                  end_reason=np.array([e.reason.value for e in obs.ends]),
                  end_loss=np.array([e.loss.value if e.loss else "" for e in obs.ends]),
                  end_target=np.array([physical_name(e.boundary.target) if e.boundary and e.boundary.target else ""
                                       for e in obs.ends]))
    result["particle_id"] = np.concatenate([np.full(len(t.time_s), t.particle_id, dtype=np.int64) for t in tracks])
    gap = raw.get("track_gap_s", study.max_step_s)
    if study.backend == "comsol":
        gap = study.field_step_s or gap
    paths, offset = [], 0
    for track in tracks:
        paths.extend((offset+i, offset+j) for i, j in track.segments(gap))
        offset += len(track.time_s)
    result["track_paths"] = np.asarray(paths, dtype=np.int64).reshape(-1, 2)
    for name in ("time_s", "position_m", "velocity_m_s"):
        result[name] = np.concatenate([getattr(t, name) for t in tracks])
    if study.analysis:
        from .signals import analyze
        extra = analyze(result, study, observation=obs, plane=plane, direction=study.plane.direction)
        metrics.update(extra.pop("metrics", {}))
        result.update(extra)
    return result


def _capture(design, flight, drives, source, end, *, instance, center_m, half_widths_m, times_s,
             max_gap_s, delay_cycles, push_v, pull_v, shield_v):
    """Observe an installed IP in its local frame. Use the earliest peak and preserve ties."""
    if instance not in design.instances:
        raise ValueError("Select the installed processor instance")
    pose = design.instances[instance][1]
    center, half = vector(center_m, 3), vector(half_widths_m, 3)
    times = array64(times_s)
    if (min(half) <= 0 or real64(max_gap_s) <= 0 or times.ndim != 1 or not len(times)
            or times[0] <= min(source.time_s) or np.any(np.diff(times) <= 0) or times[-1] > end):
        raise ValueError("Choose a positive capture box and increasing observation times inside the flight")
    primary, secondary = (instance, "lp_primary"), (instance, "lp_secondary")
    timing = Timing(oscillator=primary, cycles=delay_cycles)
    pulse = {(instance, name): real64(v) for name, v in (("push", push_v), ("pull", pull_v), ("shield", shield_v))}
    for key in (primary, secondary):
        rf = drives.channels.get(key)
        if not isinstance(rf, RFDrive) or rf.stop_s is not None:
            raise ValueError("Capture requires continuous LP primary and secondary carriers before quench")
    if any(drives.channels.get(k) != StaticDrive(0.) for k in pulse):
        raise ValueError("Start the push, pull and shield inputs at zero before extraction")
    first = flight(drives)
    snapshots = Snapshots.from_tracks(source, first["tracks"], times, max_gap_s=max_gap_s)
    positions = pose.local_position(snapshots.position_m, allow_absent=True)
    region = occupancy(snapshots, mask=np.all(abs(positions-center) <= half, axis=-1))
    choices, peaks = quench_candidates(region, window_s=(times[0], times[-1]), instance=instance)
    if not choices:
        raise ValueError("No positive capture peak in the supplied observation window")
    trigger = choices[0].trigger
    edge = trigger.observed_s
    kick = timing.after(edge, drives.channels)
    if kick >= end:
        raise ValueError("Increase the flight duration to include the extraction pulse")
    actions = (Action(primary, edge, edge), *(Action(k, kick, kick) for k in (secondary, *pulse)))
    after = drives.updated({primary: replace(drives.channels[primary], stop_s=edge),
                            secondary: replace(drives.channels[secondary], stop_s=kick),
                            **{key: PulseDrive(value, kick, None) for key, value in pulse.items()}})
    return first, Control(trigger, actions), after, dict(
        occupancy_time_s=times, occupancy_count=region.counts, occupancy_weight=region.weights,
        peak_times_s=peaks, selected_ids=region.ids_at(edge), extraction_s=kick)


def _dc_step(flight, drives, study, end):
    choice = study.replay
    key = next((k for k in drives.channels if physical_name(k) == choice.channel), None)
    if key is None or not isinstance(drives.channels[key], StaticDrive):
        raise ValueError("Select an independent DC supply for replay")
    initial = drives.channels[key].amplitude_v
    if real64(choice.voltage_v) == initial:
        raise ValueError("The replay voltage must differ from the initial setting")
    delay = Timing(delay_s=choice.delay_s)
    first = flight(drives)
    arrivals = _arrivals(first["observation"], study)
    if not len(arrivals.time_s):
        raise ValueError("Preflight did not reach the selected aperture in the requested direction")
    t = float(min(arrivals.time_s))
    edge = delay.after(t)
    if edge >= end:
        raise ValueError("The control would occur after the observation window")
    control = Control(Trigger("retrospective", t, end), (Action(key, edge, edge),))
    after = drives.updated({key: PulseDrive(choice.voltage_v - initial, edge, None, bias_v=initial)})
    return first, control, after, {}


def _controlled(design, flight, drives, study, source):
    """Decide once and replay from the original population with a checked common prefix."""
    end = float(min(source.time_s) + study.duration_s)
    if study.replay.capture:
        if study.electric != "electrodes" or study.replay.channel:
            raise ValueError("IP capture uses electrode fields and its own gate controls")
        first, control, after, extra = _capture(design, flight, drives, source, end, **study.replay.capture)
    else:
        first, control, after, extra = _dc_step(flight, drives, study, end)
    arrivals = _arrivals(first["observation"], study)
    edge = control.first_effect_s
    history = first.get("history")
    stream = None if history is None else history.conditions.random_stream
    hs1 = study.backend == "simion" and study.gas.kind != "vacuum"
    if hs1:
        stream = ("SIMION HS1", study.gas.sample_group, str(study.gas.seed))
    basis = ReplayBasis("experiment", study.backend, study.electric, stream)
    # Require actual common records strictly before the control, including at least one in flight.
    keys = tuple((track.particle_id, float(stamp)) for track in first["tracks"]
                 for stamp in track.time_s[:2] if stamp < edge)
    if len(keys) <= np.sum(source.time_s < edge):
        raise ValueError("Record a pre-control motion sample by increasing the number of output samples")
    check = PrefixCheck(source, keys, position_atol_m=1.e-11, velocity_atol_m_s=1.e-6)

    def evidence(raw, controls, table):
        tracks = {tr.particle_id: tr for tr in raw["tracks"]}
        prefix = [(pid, tracks[pid].state_at(time, side="before")) for pid, time in keys]
        return ReplayPass(source, basis, controls, prefix, observation=raw["observation"],
                          collisions=raw.get("history"), drives=table, tracks=raw["tracks"])

    second = {}

    def trace(births, *, controls):
        source.require_same_births(births)
        second.update(flight(after))
        if hs1:
            # Compare every recorded preflight state including both sides of each collision.
            # The new edge may add samples to the final step but must not change any earlier state.
            for left, right in zip(first["tracks"], second["tracks"], strict=True):
                n = left.time_s.searchsorted(edge)
                if (any(not np.array_equal(getattr(left, k)[:n], getattr(right, k)[:n])
                        for k in ("time_s", "position_m", "velocity_m_s"))
                        or np.any(np.diff(right.time_s[max(n-1, 0):right.time_s.searchsorted(edge)]) == 0)):
                    raise ValueError("HS1 pre-control history or collision states differ")
        return evidence(second, controls, after)

    replay(trace, evidence(first, (), drives), control, basis=basis, check=check,
           resolve_drives=lambda controls: after if controls else drives)
    second.update(extra, trigger_s=control.trigger.observed_s, available_s=control.trigger.available_s,
                  effective_s=edge, preflight_hit_id=arrivals.particle_id,
                  preflight_hit_time_s=arrivals.time_s, preflight_tasks=first.get("tasks", ()))
    return second


def dimensions(design, *, clearance):
    """The envelope is conservative. Only solid comparisons determine interference."""
    installed = as_assembly(design)
    bounds = installed.envelope_m
    if bounds is None:
        raise ValueError("Install physical geometry before evaluating dimensions")
    size = bounds[1]-bounds[0]
    metrics = dict(zip(("size_x_m", "size_y_m", "size_z_m"), map(float, size), strict=True))
    metrics["overall_size_m"] = float(max(size))
    if clearance and len(installed.body_members) > 1:
        from ..adapters.cadquery.step import geometry_relations, placed_solids
        solids = placed_solids(installed.solids("Instrument"))
        overlaps, contacts, minimum = geometry_relations(solids, cross_instance_only=False)
        if overlaps:
            raise ValueError(f"Intersecting solids: {next(iter(overlaps))}")
        if contacts or minimum:
            metrics["min_clearance_m"] = 0. if contacts else float(minimum[0])
    return metrics


def _field_report(result):
    metrics = {}
    for name, suffix in (("electric_v_m", "field_v_m"), ("magnetic_t", "magnetic_t")):
        if name not in result:
            continue
        values = np.linalg.norm(result[name], axis=-1)
        if values.size and np.isfinite(values).all() and np.all(result.get(name+"_status", "valid") == "valid"):
            metrics["mean_"+suffix] = float(np.mean(values))
            metrics["peak_"+suffix] = float(np.max(values))
    if "potential_v" in result and np.isfinite(result["potential_v"]).all() and "peak_field_v_m" in metrics:
        metrics["potential_span_v"] = float(np.ptp(result["potential_v"]))
    return dict(result, metrics=metrics)


def run(design, drives, study, *, native=None):
    """Run only the selected study. Native execution requires an explicitly bound submission scope."""
    study = study.resolved(design)
    if study.action == "geometry":
        if study.backend != "reference" or design is None:
            raise ValueError("Choose Reference and a physical design for geometry studies")
        return dict(metrics=dimensions(design, clearance=True))
    if study.action == "magnetostatic":
        if study.backend != "comsol" or native is None:
            raise ValueError("Magnetostatics requires a bound COMSOL session")
        return _field_report(native(None, None, study, None, ()))
    if study.action == "voltages":
        if study.backend != "reference" or design is None or drives is None:
            raise ValueError("Choose the reference method with a connected installation to inspect voltages")
        installed = as_assembly(design)
        electrodes, wiring = installed.electrical("Instrument")
        if wiring != drives.wiring or study.samples < 2 or study.duration_s <= 0:
            raise ValueError("Check installed wiring and choose a positive sampling interval")
        groups = potential_groups(electrodes.members, installed.ideal_grids)
        times = np.linspace(study.time_s, study.time_s + study.duration_s, integer(study.samples))
        values = drives.series_v(times)
        return dict(voltage_groups=[physical_name(k) for k in groups], voltage_time_s=times,
                    voltages_v=np.column_stack([values[k] for k in groups]),
                    metrics=dict(groups=len(groups), samples=len(times)))
    assembly = design if study.backend == "reference" or design is None else as_assembly(design)
    if study.backend == "reference":
        method = _reference
    elif study.backend in ("simion", "comsol") and native is not None:
        method = native
    else:
        raise ValueError("Select an available backend and bind its execution scope")
    if study.electric == "electrodes" or study.backend != "reference":
        if study.backend == "reference" or study.electric != "electrodes" or assembly is None or drives is None:
            raise ValueError("Electrode studies require an installed design, connected drives and native solver")
    if study.action not in ("trace", "field", "replay"):
        raise ValueError("Choose a field study, trace or replay")
    source = None if study.action == "field" else births(study.source)
    if source is not None and study.analysis:
        from .signals import check_readout
        check_readout(study)
    if source is not None and (integer(study.samples) < 2 or real64(study.max_step_s) <= 0 or
                               max(source.time_s) >= min(source.time_s) + real64(study.duration_s)):
        raise ValueError("All births must precede cutoff. Specify at least two samples and positive step size")
    grids = () if source is None or design is None else as_assembly(design).ideal_grids
    planes = () if source is None else (observation_plane(study), *(g.plane for g in grids))
    magnetic = magnetic_field(study.magnet)
    gas, channel = _bath(study.gas, source)
    if gas is not None and method is _reference:
        gas = gas.field() if isinstance(gas, AxialGas) else GasField.uniform((gas,))

    def flight(table):
        return method(assembly, table, study, source, planes, magnetic_field=magnetic, gas=gas, channel=channel)

    if source is None:
        return _field_report(flight(drives))
    if study.action == "replay":
        if drives is None or study.electric not in ("electrodes", "axial", "coaxial"):
            raise ValueError("Replay requires a driven field")
        raw = _controlled(assembly, flight, drives, study, source)
    else:
        raw = flight(drives)
    return summarize(raw, study, grids=grids)
