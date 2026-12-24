"""Run independent flights on the same frozen assembly and dimensionless grid."""
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
import numpy as np

from msdesign import physics, particles
from research.compact_mr.geometry import (
    detector_geometry, oa_placement, prism_geometry,
)
from msdesign.geometry.placement import scale_points
from msdesign.geometry.shapes import ObservationPlane
from msdesign.physics.kinematics import kinetic_energy_j
from msdesign.physics.quantities import array64, integer, real64, vector
from msdesign.assemblies.models import isochronous_drift as drift, mirror_period, return_phase, return_detection
from msdesign.assemblies.models.prism_injection import HANDOFF_METHOD, measure_prism_handoff, prism_response_weights
from research.compact_mr.theory import mirror_axis
from msdesign.compute.dual_stripe_mr_tof import tuning as proposals
from research.compact_mr import geometry
from msdesign.compute.dual_stripe_mr_tof import operating_point, tune_prism
from msdesign.compute.flight import extract, trace
from msdesign.analysis.beam.passage import terminal_counts
from msdesign.adapters import simion
from msdesign.adapters.simion import trajectories
from msdesign.adapters.simion.regional import region_files, response_settings_v
from msdesign.store.assets import input_reader
from msdesign.store.codecs.parameters import read_parameters as load
from msdesign.store.codecs.tables import read_archived_columns
from msdesign.store.workpoints import digest


DURATION_S = 1.6341655525637068e-3
DRIFT_SELECTION = "archived_bias_pair_v1"

# Frozen regions in mm: origin, pitch, counts and active bounds (absolute x limit, y and z ranges).
GRID = (
    ((0,-162,-360),(.5,1,.5),(181,641,1441),None),
    ((0,-146,98),(.5,.5,.5),(39,1217,463),(18,-145,461,131.5,328)),
    ((0,-146,42.5),(.5,2,.5),(39,305,245),(18,-142,458,72,131.5)),
    ((0,-82,-104),(.5,2,.5),(33,239,411),(15,-78,390,-72,72)),
    ((0,-146,-164.5),(.5,2,.5),(39,305,245),(18,-142,458,-131.5,-72)),
    ((0,-146,-329),(.5,.5,.5),(39,1217,463),(18,-145,461,-328,-131.5)),
)


def historical_prism_basis(record, *, instance):
    """Decode the frozen zero-based field vector. Keep every other boundary for validation."""
    axes = ("15", "16")
    if record.get("phase") != "steady" or tuple(record.get("axes", ())) != axes:
        raise ValueError("Historical steady responses require prism electrodes 16 and 17 in path order")
    baseline, first, second = record["voltages"]
    keys = set(map(str, range(len(baseline))))
    if not set(axes) <= keys or any(row.keys() != keys for row in (baseline, first, second)):
        raise ValueError("Incomplete historical electrode voltage vectors")
    names = dict(zip(axes, ("P1", "P2"), strict=True))

    def named(row):
        return {(instance, names.get(k, f"fixed_{k}")): value for k, value in row.items()}

    endpoints = {(instance, "P1"): named(first), (instance, "P2"): named(second)}
    return named(baseline), endpoints


def regions(base, stage, settings, *, grid=GRID, field_versions=None):
    versions = field_versions or DEFAULT_FIELD_VERSIONS
    boundary = base/versions["first_prism"] if stage == "second_prism" else None
    return region_files(base/versions[stage], grid, boundary_dir=boundary, voltages=settings)


DEFAULT_FIELD_VERSIONS = MappingProxyType(dict(first_prism="0864", second_prism="0712", stripe_focus="0876"))
NATIVE_STAGES = tuple(DEFAULT_FIELD_VERSIONS)
STAGE_FILES = {
    "oa_focus": ("run-0855/oa_focus.json", "0870/initial_states.parquet"),
    "mirror": ("run-0858/mirror.json", "mirror.parquet"),
    "drift_period": ("run-0860/drift_period.json", "asset-0211/physical_model.json"),
}


def problem(base, scale, *, step_s=4e-9, duration_s=DURATION_S, tuning=None, field_versions=None,
            pitch_m=None, prism_voltages_v=None, detector_plane=None, detector_offset_m=None):
    """Give pitch, detector plane and gap to impact in unscaled metres."""
    if (detector_plane is None) != (detector_offset_m is None):
        raise ValueError("Specify detector plane and offset together")
    if detector_plane is not None:
        if detector_plane.instance != "mr_entry" or detector_plane.half_widths_m is None:
            raise ValueError("Expected a rectangular mr_entry detector")
        detector_offset_m = real64(detector_offset_m)
        if detector_offset_m <= 0:
            raise ValueError("Detector-to-impact gap must be positive")
    scale = real64(scale)
    duration_s, step_s = simion.flight_interval(duration_s, step_s)
    if scale not in (1.,.6):
        raise ValueError("Only original and 0.6 scales verified")
    versions = DEFAULT_FIELD_VERSIONS | (field_versions or {})
    if set(versions) != set(NATIVE_STAGES) or not all(type(v) is str and v.strip() for v in versions.values()):
        raise ValueError("Unknown regional field stage")
    pitch = array64([row[1] for row in GRID] if pitch_m is None else pitch_m)
    if pitch.shape != (6,3) or (pitch <= 0).any():
        raise ValueError("Expected six finite positive XYZ pitches")
    if pitch_m is not None:
        pitch = pitch*1000
    grid = tuple((o,tuple(h),n,box) for (o,_,n,box),h in zip(GRID,pitch,strict=True))
    if tuning is not None:
        controls = dict(tuning)
        if controls.keys() - {"max_flights", "active_axes", "position_tolerance_m", "angle_tolerance_rad"}:
            raise ValueError("Unknown prism tuning conditions")
        for key in ("position_tolerance_m", "angle_tolerance_rad"):
            if controls.get(key) is not None:
                controls[key] = proposals.tolerance(controls[key])
        controls["max_flights"], controls["active_axes"] = proposals.search_limits(
            controls.get("max_flights", proposals.PrismPolicy.max_flights),
            controls.get("active_axes", proposals.PrismPolicy.active_axes))
        tuning = MappingProxyType(controls)
    return MappingProxyType(dict(base=str(Path(base).resolve()), scale=scale, step_s=step_s, duration_s=duration_s,
                field_versions=MappingProxyType(versions), grid=grid, tuning=tuning,
                prism_voltages_v=None if prism_voltages_v is None else vector(prism_voltages_v, 2),
                detector_plane=detector_plane, detector_offset_m=detector_offset_m))


def stage_inputs(stage, config, *, identify, sealed=None, executable=None):
    base = Path(config["base"])
    resolved = {key: config[key] for key in ("base","scale")}
    if stage == "drift_period":
        resolved.update(drift_selection=DRIFT_SELECTION, slow_search_v=[4.,5.,6.,7.])
    if sealed is not None:
        # A detector re-extraction consumes the Stripe trajectory and birth table.
        # Compare declared upstream settings without opening inactive assets.
        resolved = dict(sealed, **resolved)
        if stage in NATIVE_STAGES:
            for key in ("grid", "step_s"):
                resolved[key] = config[key]
            if "duration_s" in sealed or config["duration_s"] != DURATION_S:
                resolved["duration_s"] = config["duration_s"]
            versions = {k: config["field_versions"][k] for k in sealed.get("field_versions", (stage,))}
            if "field_versions" in sealed or versions[stage] != DEFAULT_FIELD_VERSIONS[stage]:
                resolved["field_versions"] = versions
        if stage == "second_prism":
            for key in ("tuning", "prism_voltages_v"):
                if key in sealed or config[key] is not None:
                    resolved[key] = config[key]
        if stage == "stripe_focus":
            name = "0870/initial_states.parquet"
            resolved["hashes"] = dict(sealed["hashes"]) | {name: identify(base/name)}
        return resolved
    if stage == "mirror":
        resolved["axis_method"] = "linear-field-closed-integrals-v1"
    if stage in ("first_prism", "second_prism", "stripe_focus"):
        resolved["injection_method"] = HANDOFF_METHOD
    paths = list(STAGE_FILES.get(stage, ()))
    if stage in NATIVE_STAGES or stage == "detector_measurement":
        resolved["extraction_method"] = simion.EXTRACTION_METHOD
    if stage in NATIVE_STAGES:
        paths += ["0870/tracing_protocol.json","0870/initial_states.parquet"]
        resolved["reference_id"] = integer(load(base/"run-0855/oa_focus.json")["reference_particle_id"])
        for key in ("grid","step_s","duration_s"):
            resolved[key] = config[key]
        applicable = ("first_prism",stage) if stage == "second_prism" else (stage,)
        versions = {key: config["field_versions"][key] for key in applicable}
        resolved["field_versions"] = versions
        resolved["programs"] = simion.programs(True, identify=identify)
        if executable is not None:
            resolved["executable"] = [str(Path(executable).resolve()),identify(executable)]
    if stage in ("second_prism","stripe_focus"):
        paths += ["run-0853/operating_request.json","0870/execution_request.json"]
        request = load(base/"run-0853/operating_request.json")
        policy = request["identity"]["request"]["prism_fit"]
        family = load(base/"0870/execution_request.json")["payload"]["regional_voltage_family"]
        if any(family[k]!=v for k,v in policy["reuse_family"].items()):
            raise ValueError("Regional field revision mismatch")
        resolved.update(family=family,prism_v=policy["initial_voltages_v"])
    if stage in NATIVE_STAGES:
        settings = resolved.get("family", {}).get("settings_v")
        field = regions(base,stage,settings,grid=config["grid"],field_versions=versions)
        resolved["dependencies"] = simion.native_inputs(base/"0870/1_instance_seed.iob",base/"world.pa",
                                                        regions=field,identify=identify)
    if stage == "second_prism":
        paths += ["asset-0211/physical_model.json",f"{versions[stage]}/cache_manifest.json"]
        resolved.update(tuning=config["tuning"],prism_voltages_v=config["prism_voltages_v"])
    if stage == "stripe_focus":
        resolved["phase_method"] = return_phase.TRACK_PHASE_METHOD
        paths.append("asset-0211/physical_model.json")
    if stage == "detector_measurement":
        paths.extend(STAGE_FILES["oa_focus"])
        oa = oa_placement(load(base/"run-0855/oa_focus.json"))
        plane, offset = config["detector_plane"], config["detector_offset_m"]
        if plane is None:
            paths.append("run-0884/detector_measurement.json")
            plane, offset = detector_geometry(load(base/paths[-1]))
        resolved.update(detector_plane=asdict(plane), detector_offset_m=offset,
                        birth_axis=oa.vector([0., 0., 1.]).tolist())
    resolved["hashes"] = {p: identify(base/p) for p in paths}
    return resolved


def check_archived_inputs(point, expected):
    """Resume historical operating points with original input evidence."""
    archived = point.inputs
    if "native" not in archived or "request" not in archived:
        return False
    if any(DEFAULT_FIELD_VERSIONS[key]!=value for key,value in expected.get("field_versions", {}).items()):
        return False
    for key in ("base","scale","grid","step_s","slow_search_v","programs","family","prism_v","tuning",
                "extraction_method", "phase_method", "reference_id", "drift_selection",
                "injection_method", "axis_method"):
        if key in expected and archived.get(key) != expected[key]:
            return False
    if "duration_s" in expected and expected["duration_s"] != DURATION_S:
        return False
    for key in ("prism_voltages_v","detector_plane"):
        if expected.get(key) is not None:
            return False
    return all(archived.get(old_key, {}).get(path) == digest
               for new_key,old_key in (("hashes","hashes"),("dependencies","native"))
               for path,digest in expected.get(new_key, {}).items())


def release(base, scale):
    table = read_archived_columns(base/"0870/initial_states.parquet",
        ("particle_id", "weight", "time_s", "position_m", "velocity_m_s", "mass_kg", "charge_state"))
    species = physics.ion(524,1)
    if not np.allclose(table["mass_kg"],species.mass_kg,atol=0,rtol=1e-14) or set(table["charge_state"])!={1}:
        raise ValueError("OA species mismatch")
    # 0870 is the central ray and the two axial perturbations for detector focusing.
    return particles.ParticleRelease(species=species, particle_id=table["particle_id"],
        role="reference", cohort="oa-focus-0870",
        weight=table["weight"],time_s=table["time_s"],velocity_m_s=table["velocity_m_s"],
        position_m=scale_points(table["position_m"],factor=scale))


def _analytic(stage, inputs, parent, result):
    base, s = Path(inputs["base"]), inputs["scale"]
    if stage=="oa_focus":
        source = release(base,s)
        oa = load(base/"run-0855/oa_focus.json")
        v = oa["reference_state"]["velocity_m_s"][2]
        energy = kinetic_energy_j(source.species,v)/source.species.charge_c
        np.testing.assert_allclose(energy,oa["mirror_axial_energy_per_charge_v"],atol=1e-8,rtol=0)
        return dict(result,mode="archived_injection",axial_v=energy,source=oa["source_run_id"],
                    entry_m=(np.array(oa["reference_state"]["position_mm"])*.001*s).tolist())
    if stage=="mirror":
        fit = load(base/"run-0858/mirror.json")
        voltage = fit["voltages_v"]
        energy = parent.result["axial_v"]
        np.testing.assert_allclose(energy,fit["energies_per_charge_v"][1],rtol=0,atol=1e-8)
        z, field, _ = mirror_axis(base/"mirror.parquet", voltage, scale=s)
        period = mirror_period.sampled_period(z,field,energy)
        np.testing.assert_allclose(period.reduced_period_m_v,fit["reduced_period_mm_per_sqrt_v"]*.001*s,
                                   rtol=1e-9,atol=0)
        return dict(result,mode="axis_integral",voltages_v=voltage,axial_v=energy,
                    reduced_period_m_v=period.reduced_period_m_v,turns_m=period.turns_m,
                    reduced_action_m_sqrt_v=period.reduced_action_m_sqrt_v)
    if stage=="drift_period":
        g = geometry.from_physical_model(load(base/"asset-0211/physical_model.json")).scaled(s)
        fit = load(base/"run-0860/drift_period.json")
        if tuple(fit["voltages_v"]) != tuple(parent.result["voltages_v"]):
            raise ValueError("Mirror voltage changed")
        selection = drift.select_stripe_drift(axial_energy_v=parent.result["axial_v"],
            mirror_reduced_period_m_v=parent.result["reduced_period_m_v"],entry_m=0,
            turn_m=g.drift_length_m,widths_m=g.widths_m,
            bias_seed_v=fit["stripe_seed_biases_v"],quadrature_order=256,
            slow_search_v=inputs["slow_search_v"],target_k=fit["target_period_ratio"],
            energy_tolerance_v=1e-8,ratio_tolerance=1e-7)
        # This replay is identified by the archived pair, not by global root uniqueness.
        matches = [c for c in selection.candidates
                   if np.allclose(c.biases_v, fit["stripe_seed_biases_v"], atol=1e-7, rtol=0)]
        if selection.search.rejected or len(matches) != 1:
            raise ValueError(f"Unresolved archived stripe match: {selection.search.status}, {len(matches)} matches")
        candidate, = matches
        ideal = candidate.drift
        np.testing.assert_allclose(ideal.period_ratio,fit["target_period_ratio"],atol=1e-7,rtol=0)
        return dict(result,mode="hard_boundary",target_k=fit["target_period_ratio"],
                    search=asdict(selection.search),
                    biases_v=fit["stripe_seed_biases_v"],**asdict(ideal))

    raise ValueError(f"Unknown analytical stage {stage}")


def measure(stage, inputs, parent, previous_work, *, run=None, recent=None):
    result = dict(valid=True, accepted=True, qualified=None)
    if stage in NATIVE_STAGES:
        return _native(stage, inputs, parent, run, recent, result)
    if stage != "detector_measurement":
        return _analytic(stage, inputs, parent, result)

    s = inputs["scale"]
    source = release(Path(inputs["base"]), s)
    plane = ObservationPlane(**inputs["detector_plane"]).scaled(s)
    offset = inputs["detector_offset_m"] * s
    ident = parent.result["attempt"]
    if previous_work is None or previous_work.name != ident:
        raise ValueError("No matching verified stripe trial")
    tracks = recent.get(ident) if recent is not None else None
    obs = extract(previous_work, source, [plane], reader=trajectories, tracks=tracks)
    arrivals = obs.select(plane=plane,direction=-1)
    focus = return_detection.detector_focus(arrivals, offset_m=offset, reference_ids=source.particle_id,
                                    birth_axis=inputs["birth_axis"])
    return dict(result,mode="extracted",attempt=ident,field=parent.result["field"],
                target_k=parent.result["target_k"],scale=s,
                tof_s=arrivals.tof_s()[arrivals.event_rows_in_birth_order()].tolist(),**asdict(focus))


def _native(stage, inputs, parent, run, recent, result):
    base, s = Path(inputs["base"]), inputs["scale"]
    source = release(base, s)
    reference, = source.rows_for([inputs["reference_id"]], coverage="subset")
    protocol = load(base/"0870/tracing_protocol.json")
    planes, handoff = prism_geometry(protocol, s, reference_id=inputs["reference_id"])
    seed = base/"0870/1_instance_seed.iob"
    carrier = base/"world.pa"
    settings = inputs.get("family", {}).get("settings_v")
    target_k = parent.result["target_k"]
    result.update(target_k=target_k,mode="native",scale=s)
    if stage=="stripe_focus" and tuple(parent.result["prism_v"]) != tuple(inputs["prism_v"]):
        raise ValueError("Tuned voltage requires a matching stripe field")
    if "executable" not in inputs:
        raise ValueError("New flights require a SIMION executable")
    options = dict(executable=Path(inputs["executable"][0]), seed_iob=seed, carrier_pa=carrier,
                   duration_s=inputs["duration_s"],
                   origin_m=np.array(inputs["grid"][0][0])*.001*s,scale=s,
                   max_step_s=inputs["step_s"],regional=True,dependencies=inputs["dependencies"],
                   executable_identity=inputs["executable"][1],program_ids=inputs["programs"])
    def field_regions(voltages):
        return regions(base,stage,voltages,grid=inputs["grid"],field_versions=inputs["field_versions"])

    def evidence(path, field, observation):
        return dict(result,attempt=path.name,field=str(field[-1]["path"]),
                    dependencies=inputs["dependencies"],
                    terminal_counts=[row._asdict() for row in terminal_counts(observation)])

    if stage=="second_prism":
        tuning = inputs["tuning"] or {}
        target = proposals.PrismTarget(0,parent.result["target_angle_rad"],
            tuning.get("position_tolerance_m"),tuning.get("angle_tolerance_rad"))
        model = load(base/"asset-0211/physical_model.json")
        polarity = model["prism_transport"]["two_prism_injection_l0"]["voltage_polarity_contract"]
        window = polarity["current_initial_search_window_v"]
        policy = proposals.PrismPolicy(inputs["prism_voltages_v"] or inputs["prism_v"],
            (window["prism_1"], window["prism_2"]),
            **{k: tuning[k] for k in ("max_flights", "active_axes") if k in tuning})
        field_id = digest({k: v for k, v in inputs.items() if k not in ("tuning", "prism_voltages_v")})
        basis = load(base/inputs["field_versions"][stage]/"cache_manifest.json")["identity"]["basis_namespace"]
        baseline_v, endpoints_v = historical_prism_basis(basis, instance="mr_entry")

        @lru_cache(maxsize=1)
        def response(pair):
            weights = prism_response_weights(
                pair, channels=(("mr_entry", "P1"), ("mr_entry", "P2")), baseline_v=baseline_v, endpoints_v=endpoints_v,
                reference_charge_state=polarity["reference_charge_state_e"])
            return response_settings_v(weights, settings_v=settings if pair == tuple(inputs["prism_v"]) else None)
        response(policy.seed_v)

        def fly(scope, pair):
            return simion.fly(scope, source, namespace="mr/"+parent.ref,
                              regions=field_regions(response(pair)), **options)

        def analyze(pair,path):
            tracks = simion.read_trajectories(path,source,trial=path.name)
            observation = extract(path,source,planes,reader=trajectories,tracks=tracks)
            data = evidence(path,field_regions(response(pair)),observation)
            try:
                state = measure_prism_handoff(tracks.tracks[reference], stage=stage, **handoff)
            except ValueError as exc:
                return proposals.PrismTrial(pair,field_id,"invalid"), dict(data,valid=False,reason=str(exc))
            trial = proposals.PrismTrial(pair,field_id,"valid",state.turn_y_m,state.angle_rad)
            return trial,dict(data,prism_v=pair,settings_v=response(pair),**asdict(state))
        decision,data = tune_prism(target,policy,run=run,field_id=field_id,upstream=parent.ref,
                                   fly=fly, analyze=analyze)
        if data is None or decision.action not in ("measured","qualified"):
            raise ValueError(f"No usable P2 measurement {decision}")
        return dict(data, angle_error_rad=data["angle_rad"]-target.angle_rad,
                    accepted=proposals.accepts_handoff(decision,data["angle_rad"]),
                    qualified=True if decision.action=="qualified" else None)

    field = field_regions(settings)
    flight = trace(source, scope=run.scope("fly", upstream=parent.ref), method=simion.fly,
                   reader=trajectories, planes=planes, namespace="mr", regions=field,
                   with_tracks=True, **options)
    track = flight.tracks.tracks[reference]
    result = evidence(flight.work,field,flight.observation)
    if stage=="first_prism":
        return dict(result,target_angle_rad=parent.result["injection_angle_rad"],**asdict(measure_prism_handoff(track, stage=stage, **handoff)))
    if stage=="stripe_focus":
        if recent is not None:
            recent.clear()
            recent[flight.work.name] = flight.tracks
        g = geometry.from_physical_model(load(base/"asset-0211/physical_model.json")).scaled(s)
        entry = measure_prism_handoff(track, stage="second_prism", **handoff)
        regions_m = (handoff["negative_mirror_bounds_z_m"], handoff["positive_mirror_bounds_z_m"])
        phase = return_phase.phase_from_track(track, target_k=target_k, after_time_s=entry.time_s,
                                            mirror_regions_m=regions_m)
        return dict(result,entry=asdict(entry), **asdict(phase),
                    residual_m=phase.residual_m(turn_y_m=g.drift_length_m,phase_y_m=0))


def study(run, base, scale, *, executable=None, stop_after=None, resume=None, start_from=None,
          step_s=4e-9, duration_s=DURATION_S, tuning=None, field_versions=None, pitch_m=None,
          prism_voltages_v=None, detector_plane=None, detector_offset_m=None):
    config = problem(base,scale,step_s=step_s,duration_s=duration_s,tuning=tuning,field_versions=field_versions,
                     pitch_m=pitch_m,prism_voltages_v=prism_voltages_v,detector_plane=detector_plane, detector_offset_m=detector_offset_m)
    recent = {}

    identify = input_reader(run.inputs.identify)

    def resolve(stage, config, **options):
        return stage_inputs(stage, config, identify=identify, executable=executable, **options)

    def measure_stage(stage, inputs, parent, previous_work):
        native = run if stage in NATIVE_STAGES else None
        return measure(stage, inputs, parent, previous_work, run=native, recent=recent)
    return operating_point(config,root=run.root,measure=measure_stage,stage_inputs=resolve,identify=identify,
                           check_inputs=check_archived_inputs,offline_stage="detector_measurement",
                           stop_after=stop_after,resume=resume,start_from=start_from)
