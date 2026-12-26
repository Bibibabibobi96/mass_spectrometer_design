"""Bind one authorized study to native field and motion operations."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..compute.flight import trace
from ..execution import Run
from ..fields.accuracy import FieldAccuracy, Refinement, Resolution
from ..fields.drive import StaticDrive
from ..fields.electric import UniformField
from ..fields.response import GridDomain
from ..geometry.extent import Extent
from ..geometry.solids import Extrude, Sweep, bore, primitives
from ..physics.quantities import array64, integer, real64
from ..store.assets import asset
from ..tracing.crossings import observe_tracks
from ..tracing.motion import MotionOrigin


@dataclass(frozen=True)
class NativeSettings:
    """Local program locations and cumulative limits at the authorized batch root."""
    executable: str = ""
    seed_iob: str = ""
    bin_dir: str = ""
    version: str = ""
    fly_limit: int = 0
    solve_limit: int = 0
    exploration_mib: int = 0
    cores: int = 1
    hs1_program: str = ""
    steps_per_mfp: int = 40

    def check_new_submission(self, backend, action):
        """Reject impossible first evaluations before preparing any native files."""
        minimum = 2 if action == "replay" else 1
        if backend == "comsol":
            if integer(self.solve_limit) < minimum:
                raise ValueError(f"Allow at least {minimum} COMSOL solves in Settings")
            if integer(self.exploration_mib) <= 0:
                raise ValueError("Set a positive unmeasured native action allowance in MiB for a new COMSOL model")
        elif backend == "simion" and action != "field" and integer(self.fly_limit) < minimum:
            raise ValueError(f"Allow at least {minimum} SIMION flights in Settings")


def native_files(settings: NativeSettings, study):
    """Check the files needed by this study without creating a Run or invoking a program."""
    if study.backend == "simion":
        paths = [Path(settings.executable)]
        if study.action != "field":
            paths.append(Path(settings.seed_iob))
            if study.gas.kind != "vacuum":
                paths.append(Path(settings.hs1_program))
    elif study.backend == "comsol":
        if not settings.version or not settings.bin_dir:
            raise ValueError("Specify the installed COMSOL bin directory and version")
        paths = [Path(settings.bin_dir)/file for file in ("comsolcompile.exe", "comsolbatch.exe")]
    else:
        raise ValueError("Select SIMION or COMSOL")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing {study.backend} program or workbench: {path}")
    return tuple(paths)


def check_magnet(study):
    from ..adapters.comsol.magnetic import validate_magnetic
    if study.backend != "comsol":
        raise ValueError("Use COMSOL for the magnetostatic action")
    validate_magnetic(study.magnet, study.bounds_m, study.points_m, mesh_level=study.mesh_level)


def native_session(root, settings: NativeSettings, study, *, solved=None):
    """Keep a single Run for the selected backend, including replay and scan candidates."""
    native_files(settings, study)
    backend, action = study.backend, study.action
    exploration = integer(settings.exploration_mib) << 20
    if exploration < 0:
        raise ValueError("Specify a nonnegative exploration allocation in MiB")
    run = Run(root, limits=None if solved else dict(fly=settings.fly_limit, solve=settings.solve_limit))

    def native(design, drives, study, source, planes, *, magnetic_field=None, gas=None, channel=None):
        if (study.backend, study.action) != (backend, action):
            raise ValueError("Use the requested backend and action")
        if action == "magnetostatic":
            check_magnet(study)
        elif (study.electric != "electrodes"
                or (source is None) != (study.action == "field")):
            raise ValueError("Bind an electrode study to its selected native method and birth population")
        if gas is not None or channel is not None:
            if source is None or backend == "comsol":
                raise ValueError("Native gas requires motion with individually recorded collision states")
            if not settings.hs1_program:
                raise ValueError("Select the installed SIMION HS1 program for collisions")
        if magnetic_field is not None and (source is None or not isinstance(magnetic_field, UniformField)
                and not (backend == "simion" and isinstance(magnetic_field, GridDomain))):
            raise ValueError("Native motion requires a uniform magnetic field or a supported SIMION map")
        tasks = []

        def scope(kind, upstream=None):
            submission = run.scope(kind, upstream=upstream, compile_first=backend == "comsol",
                                   cores=settings.cores if backend == "comsol" or kind == "prepare" else None)

            def send(op):
                if exploration:
                    run.space.exploration[op.method] = exploration
                before = len(run.reservations)
                work = submission.send(op)
                tasks.append(dict(kind=op.kind, method=op.method, work=str(work), reused=len(run.reservations) == before))
                return work

            return replace(submission, send=send)

        if action == "magnetostatic":
            from ..adapters.comsol.magnetic import solve_magnetic, read_magnetic
            program = settings.bin_dir, settings.version
            if solved:
                work = solved
                tasks.append(dict(kind="solve", method="comsol", work=str(work), reused=True))
            else:
                work = solve_magnetic(scope("solve"), *program, sources=study.magnet,
                                      bounds_m=study.bounds_m, mesh_level=study.mesh_level)
            read, values = read_magnetic(scope("read", work.name), *program, work/"magnetic.mph",
                                         points_m=study.points_m)
            return dict(points_m=array64(study.points_m), field_time_s=np.array([0.]), magnetic_t=values[None],
                        work=str(read), tasks=tuple(tasks), field_model="Axisymmetric magnetostatics · vacuum probes")

        geometry, wiring = design.electrical("Instrument")
        if drives.wiring is None:
            drives = wiring.bind(drives.channels)
        elif drives.wiring != wiring:
            raise ValueError("Voltage connections differ from installed wiring")
        domain = Extent(*study.bounds_m)
        points = array64(study.points_m)
        if (points.ndim != 2 or not len(points) or points.shape[1] != 3
                or np.any(points <= domain.low_m) or np.any(points >= domain.high_m)):
            raise ValueError("Choose probe points inside the field domain")
        if source is not None:
            if (np.any(source.position_m <= domain.low_m) or np.any(source.position_m >= domain.high_m)
                    or source.time_s.max() >= source.time_s.min()+real64(study.duration_s)):
                raise ValueError("All releases must lie within the common domain and before the study cutoff")
        args = scope, settings, study, geometry, design.ideal_grids, drives, source, planes, magnetic_field
        if backend == "simion":
            result = _simion(*args, design.required_bores, domain, gas, channel)
        else:
            result = _comsol(*args)
        model = "Electrostatic snapshot at the selected experiment time" if source is None else (
            "SIMION adjustable response arrays" if backend == "simion" else "COMSOL transient electrode fields")
        if design.mechanical_keys:
            model += ". Electrode projection excludes mechanical bodies from field and collision boundaries."
        return dict(result, work=tasks[-1]["work"], tasks=tuple(tasks), field_model=model)

    return native


def _snapshot(points, potential, electric, time_s):
    return dict(points_m=points, field_time_s=np.array([real64(time_s)]),
                potential_v=potential[None], electric_v_m=electric[None])


def _simion(scope, settings, study, geometry, grids, drives, source, planes, magnetic, bores, domain, gas, channel):
    from ..adapters import simion
    from ..adapters.simion.delivery import project_inputs
    from ..adapters.simion.probes import read_field_samples, sample_pa

    projection = project_inputs(geometry, drives=drives, ideal_grids=grids, required_bores=bores,
                                origin_m=domain.low_m, extent_m=np.subtract(domain.high_m, domain.low_m),
                                pitch_m=study.pitch_m, surface=study.surface,
                                deflection_m=study.deflection_m or None, max_memory_bytes=None)
    hs1 = None
    if gas is not None or channel is not None:
        from ..adapters.gas import ElasticBath
        from ..adapters.simion.gas import HS1
        hs1 = HS1(ElasticBath(gas, channel), Path(settings.hs1_program), study.gas.sample_group,
                  study.gas.seed, settings.steps_per_mfp)
    options = dict(executable=settings.executable, namespace="electrodes")
    field = simion.prepare_basis(scope("prepare"), projection, convergence=study.convergence, **options)
    points = array64(study.points_m)
    if source is None:
        v, e = sample_pa(scope("read", field.parent.name), settings.executable, field,
                         points-domain.low_m, voltages_v=drives.voltages_v(study.time_s))
        return _snapshot(points, v, e, study.time_s)
    dynamic = any(type(d) is not StaticDrive for d in drives.channels.values())
    flight = trace(source, scope=scope("fly", field.parent.name), method=simion.fly, reader=simion,
                   planes=planes, with_tracks=True, drives=drives, drive_record=dynamic,
                   probes_m=() if dynamic else points, carrier_pa=field, seed_iob=settings.seed_iob,
                   workbench_m=study.bounds_m, origin_m=domain.low_m, magnetic_field=magnetic, hs1=hs1,
                   duration_s=study.duration_s, max_step_s=study.max_step_s, common_stop=True, **options)
    result = _simion_motion(flight.tracks, flight.observation)
    if not dynamic:
        result.update(_snapshot(points, *read_field_samples(flight.work, points), source.time_s.min()))
    return result


def _simion_motion(motion, observation):
    # The reader keeps equal timestamps only for a validated HS1 incident/outgoing pair.
    jumps = [(t, i) for t in motion.tracks if t.has_jumps for i in np.flatnonzero(np.diff(t.time_s) == 0)]
    return dict(tracks=motion.tracks, observation=observation,
                collision_id=np.array([t.particle_id for t, i in jumps], dtype=np.int64),
                collision_time_s=np.array([t.time_s[i] for t, i in jumps]),
                collision_position_m=np.array([t.position_m[i] for t, i in jumps]).reshape(-1, 3))


def _mesh(overall_m, refinements=()):
    return FieldAccuracy(Resolution.isotropic(overall_m), tuple(
        Refinement(tuple(owner), Extent(*box), Resolution.isotropic(h)) for owner, box, h in refinements))


def _comsol(scope, settings, study, geometry, grids, drives, source, planes, magnetic):
    from ..adapters.comsol import drive
    from ..adapters.comsol.geometry import run_geometry

    if source is not None and grids and study.recover_field:
        raise ValueError("Disable field recovery across ideal grids to preserve jumps")
    mesh = dict(accuracy=_mesh(**study.accuracy)) if study.accuracy else dict(mesh_level=study.mesh_level)
    program = settings.bin_dir, settings.version
    sampled = {(k, e.body.name): study.sample_atol_m for k, e in geometry.members if isinstance(e.body.shape, Sweep)}
    measurements = None
    if sampled and real64(study.sample_atol_m) <= 0:
        raise ValueError("Specify the sample bounds tolerance for swept conductors")
    # Profile extrusions and compound cuts have no simple analytic volume in this projection.
    compound = tuple((k, e) for k, e in geometry.members
                     if (bore(e.body.shape) is not None and len(e.body.shape.tools) > 1)
                     or any(isinstance(s, Extrude) for s in primitives(e.body.shape)))
    if sampled or compound:
        from ..adapters.cadquery import measure_solid, placed_solids
        target = geometry if sampled else replace(geometry, members=compound)
        measurements = {k: measure_solid(o) for k, o in placed_solids(target).items()}
    prepared, _ = run_geometry(scope("prepare"), *program, geometry=geometry, ideal_grids=grids,
                               measurements=measurements, sample_atol_m=sampled)
    args = scope("solve", prepared.name), *program, prepared, geometry
    options = dict(ideal_grids=grids, bounds_m=study.bounds_m, probes_m=study.points_m, **mesh)
    if source is None:
        _, samples = drive.solve_static(*args, drives.voltages_v(study.time_s), **options)
        return _snapshot(*samples, study.time_s)
    work, result = drive.solve_electrodes(*args, drives, source, times_s=(0., study.duration_s),
                                           max_step_s=study.field_step_s or study.max_step_s,
                                           max_particle_step_s=study.max_step_s, magnetic_field=magnetic,
                                           particle_times_s=study.particle_times_s, recover_field=study.recover_field, **options)
    origin = MotionOrigin(source, work.name)
    result = replace(result, origin=origin, tracks=tuple(replace(t, origin=origin) for t in result.tracks))
    return _electrode_motion(work, source, planes, drive, result)


def _electrode_motion(work, source, planes, reader, result):
    reader.require_tracks(work, source, result, trial=work.name)
    obs = observe_tracks(source, result.tracks, planes, method=reader.EXTRACTION_METHOD)
    return dict(tracks=result.tracks, observation=obs, points_m=result.probes_m, field_time_s=result.time_s,
                potential_v=result.potential_v, electric_v_m=result.field_v_m, force_field_v_m=result.force_field_v_m,
                mesh_edges_m=result.mesh_edges_m, grid_faces=result.grid_faces)


def read_native_motion(root, trial, source, planes, *, backend):
    """Read a selected published trial and extract new planes without startup authority."""
    if backend == "comsol":
        from ..adapters.comsol import drive
        work = asset(Path(root), trial, kind="solve")
        motion = drive.read_trajectories(work, source, trial=trial)
        return _electrode_motion(work, source, planes, drive, motion)
    if backend == "simion":
        from ..adapters import simion
        work = asset(Path(root), trial, kind="fly")
        motion = simion.read_trajectories(work, source, trial=trial)
        return _simion_motion(motion, observe_tracks(source, motion.tracks, planes, method=simion.EXTRACTION_METHOD))
    raise ValueError("Select SIMION or COMSOL")
