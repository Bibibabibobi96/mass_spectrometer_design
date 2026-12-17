"""对同一冻结装配做无量纲网格相同的两次独立追踪。"""
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq

from msdesign import physics, particles
from msdesign.assemblies.orthogonal_accelerator__multi_reflection_tof.geometry import (
    detector_geometry, oa_placement, observation_planes,
)
from msdesign.geometry.placement import scale_points
from msdesign.geometry.shapes import ObservationPlane
from msdesign.physics.quantities import real64
from msdesign.components.multi_reflection_tof import geometry, mirror, drift, prism, stripe, detector
from msdesign.compute.multi_reflection_tof import operating_point, tune_prism
from msdesign.compute.flight import extract, trace
from msdesign.adapters import simion
from msdesign.adapters.simion.regional import region_files, response_settings_v
from msdesign.store.assets import asset, identity
from msdesign.tracing.terminal import TerminalReason


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


DURATION_S = 1.6341655525637068e-3

# 冻结工况六区，原点、格距、点数、有效框 (|x|上限,y下上界,z下上界)，单位 mm。
GRID = [
    ((0,-162,-360),(.5,1,.5),(181,641,1441),None),
    ((0,-146,98),(.5,.5,.5),(39,1217,463),(18,-145,461,131.5,328)),
    ((0,-146,42.5),(.5,2,.5),(39,305,245),(18,-142,458,72,131.5)),
    ((0,-82,-104),(.5,2,.5),(33,239,411),(15,-78,390,-72,72)),
    ((0,-146,-164.5),(.5,2,.5),(39,305,245),(18,-142,458,-131.5,-72)),
    ((0,-146,-329),(.5,.5,.5),(39,1217,463),(18,-145,461,-328,-131.5)),
]


def regions(base, stage, settings, *, grid=GRID, field_versions=None):
    versions = field_versions or DEFAULT_FIELD_VERSIONS
    boundary = base/versions["first_prism"] if stage == "second_prism" else None
    return region_files(base/versions[stage], grid, boundary_dir=boundary, voltages=settings)


DEFAULT_FIELD_VERSIONS = dict(first_prism="0864",second_prism="0712",
                              stripe_focus="0876")
NATIVE_STAGES = tuple(DEFAULT_FIELD_VERSIONS)
STAGE_FILES = {
    "oa_focus": ("run-0855/oa_focus.json", "0870/initial_states.parquet"),
    "mirror": ("run-0858/mirror.json", "mirror.parquet"),
    "drift_period": ("run-0860/drift_period.json", "asset-0211/physical_model.json"),
}


def problem(base, scale, *, step_s=4e-9, duration_s=DURATION_S, tuning=None, field_versions=None,
            pitch_m=None, prism_voltages_v=None, detector_plane=None, detector_offset_m=None):
    """格距、探测面及其至碰撞面的距离均按未缩放的米值给出。"""
    if (detector_plane is None) != (detector_offset_m is None):
        raise ValueError("自定义探测面及其偏移须一并给出")
    if detector_plane is not None:
        if detector_plane.instance != "mr_entry" or detector_plane.half_widths_m is None:
            raise ValueError("该装配要求 mr_entry 的矩形探测面")
        detector_offset_m = real64(detector_offset_m)
        if detector_offset_m <= 0:
            raise ValueError("探测面到碰撞面须有正间距")
    if scale not in (1.,.6):
        raise ValueError("本次只验证原版和 0.6 倍")
    if not 0 < step_s <= duration_s < float("inf"):
        raise ValueError("时步与持续时间须有限且满足 0 < step_s ≤ duration_s")
    versions = DEFAULT_FIELD_VERSIONS | (field_versions or {})
    if set(versions) != set(NATIVE_STAGES):
        raise ValueError("未知区域场阶段")
    pitch = np.asarray([row[1] for row in GRID] if pitch_m is None else pitch_m,
                       dtype=np.float64)
    if pitch.shape != (6,3) or not np.isfinite(pitch).all() or (pitch <= 0).any():
        raise ValueError("六区格距须为六组三轴有限正值")
    if pitch_m is not None:
        pitch = pitch*1000
    grid = [(o,h.tolist(),n,box) for (o,_,n,box),h in zip(GRID,pitch,strict=True)]
    return dict(base=str(Path(base).resolve()),scale=float(scale),step_s=step_s,duration_s=duration_s,
                field_versions=versions,grid=grid,tuning=tuning,
                prism_voltages_v=None if prism_voltages_v is None else list(map(float,prism_voltages_v)),
                detector_plane=detector_plane, detector_offset_m=detector_offset_m)


def stage_inputs(stage, config, run, *, sealed=None, identify=None):
    base = Path(config["base"])
    identify = run.fingerprint if identify is None else identify
    resolved = {key: config[key] for key in ("base","scale")}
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
    paths = list(STAGE_FILES.get(stage, ()))
    if stage == "drift_period":
        resolved["slow_search_v"] = [4.,5.,6.,7.]
    if stage in NATIVE_STAGES:
        paths += ["0870/tracing_protocol.json","0870/initial_states.parquet"]
        for key in ("grid","step_s","duration_s"):
            resolved[key] = config[key]
        applicable = ("first_prism",stage) if stage == "second_prism" else (stage,)
        versions = {key: config["field_versions"][key] for key in applicable}
        resolved["field_versions"] = versions
        resolved["programs"] = simion.programs(True)
        if run.simion is not None:
            resolved["executable"] = [str(run.simion.resolve()),identify(run.simion)]
    if stage in ("second_prism","stripe_focus"):
        paths += ["run-0853/operating_request.json","0870/execution_request.json"]
        request = load(base/"run-0853/operating_request.json")
        policy = request["identity"]["request"]["prism_fit"]
        family = load(base/"0870/execution_request.json")["payload"]["regional_voltage_family"]
        if any(family[k]!=v for k,v in policy["reuse_family"].items()):
            raise ValueError("区域场代次不匹配")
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
    """允许从具备原输入证据的旧工作点继续。"""
    archived = point.inputs
    if "native" not in archived or "request" not in archived:
        return False
    if any(DEFAULT_FIELD_VERSIONS[key]!=value for key,value in expected.get("field_versions", {}).items()):
        return False
    for key in ("base","scale","grid","step_s","slow_search_v","programs","family","prism_v","tuning"):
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
    table = pq.read_table(base/"0870/initial_states.parquet").to_pydict()
    species = physics.ion(524,1)
    if not np.allclose(table["mass_kg"],species.mass_kg,atol=0,rtol=1e-14) or set(table["charge_state"])!={1}:
        raise ValueError("不匹配的 OA 物种")
    return particles.ParticleRelease(species=species,particle_id=table["particle_id"],
        weight=table["weight"],time_s=table["time_s"],velocity_m_s=table["velocity_m_s"],
        position_m=scale_points(table["position_m"],factor=scale))


def measure(stage, inputs, parent, run, *, recent=None):
    base, s = Path(inputs["base"]),inputs["scale"]
    result = dict(valid=True,accepted=True,qualified=None)
    if stage=="oa_focus":
        source = release(base,s)
        oa = load(base/"run-0855/oa_focus.json")
        v = oa["reference_state"]["velocity_m_s"][2]
        energy = mirror.axial_energy_j(source.species,v)/source.species.charge_c
        np.testing.assert_allclose(energy,oa["mirror_axial_energy_per_charge_v"],atol=1e-8,rtol=0)
        return dict(result,mode="archived_injection",axial_v=energy,source=oa["source_run_id"],
                    entry_m=(np.array(oa["reference_state"]["position_mm"])*.001*s).tolist())
    if stage=="mirror":
        fit = load(base/"run-0858/mirror.json")
        voltage = fit["voltages_v"]
        energy = parent.result["axial_v"]
        np.testing.assert_allclose(energy,fit["energies_per_charge_v"][1],rtol=0,atol=1e-8)
        table = pq.read_table(base/"mirror.parquet")
        z = np.array(table["z_mm"])*.001*s
        field = sum(np.array(table[f"mirror_{letter}_ez_v_per_mm"])*v/10000
                    for letter,v in zip("BCDE",voltage,strict=True))*1000/s
        period = mirror.sampled_period(z,field,energy)
        np.testing.assert_allclose(period.reduced_period_m_v,fit["reduced_period_mm_per_sqrt_v"]*.001*s,
                                   rtol=1e-9,atol=0)
        return dict(result,mode="axis_quadrature",voltages_v=voltage,axial_v=energy,**asdict(period))
    if stage=="drift_period":
        g = geometry.from_physical_model(load(base/"asset-0211/physical_model.json")).scaled(s)
        fit = load(base/"run-0860/drift_period.json")
        if fit["voltages_v"]!=parent.result["voltages_v"]:
            raise ValueError("镜电压已改变")
        selection = drift.select_stripe_drift(axial_energy_v=parent.result["axial_v"],
            mirror_reduced_period_m_v=parent.result["reduced_period_m_v"],entry_m=0,
            turn_m=g.drift_length_m,widths_m=(g.stripe_1_path_m,g.stripe_2_path_m),
            bias_seed_v=fit["stripe_seed_biases_v"],quadrature_order=256,
            slow_search_v=inputs["slow_search_v"],target_k=fit["target_period_ratio"],
            energy_tolerance_v=1e-8,ratio_tolerance=1e-7)
        if selection.status!="selected":
            raise ValueError(selection.status)
        candidate, = selection.candidates
        ideal = candidate.drift
        np.testing.assert_allclose(candidate.biases_v,fit["stripe_seed_biases_v"],atol=1e-7,rtol=0)
        np.testing.assert_allclose(ideal.period_ratio,fit["target_period_ratio"],atol=1e-7,rtol=0)
        return dict(result,mode="hard_boundary",target_k=fit["target_period_ratio"],
                    biases_v=fit["stripe_seed_biases_v"],**asdict(ideal))

    source = release(base,s)
    if stage == "detector_measurement":
        plane = ObservationPlane(**inputs["detector_plane"]).scaled(s)
        offset = inputs["detector_offset_m"] * s
        ident = parent.result["attempt"]
        # study passes its trajectory cache after operating_point verifies the parent.
        path = run.root / ident if recent is not None else asset(run.root,ident,kind="fly")
        tracks = recent.get(ident) if recent is not None else None
        if tracks is None:
            tracks = simion.read_trajectories(path,source)
        obs = extract(path,source,[plane],tracer=simion,tracks=tracks)
        arrivals = obs.select(plane=plane,direction=-1)
        hits = [t.particle_id for t in tracks if t.terminal_reason==TerminalReason.COLLISION
                and plane.in_aperture(t.position_m[-1])
                and abs(plane.signed_distance_m(t.position_m[-1])+offset)<1e-8]
        focus = detector.detector_focus(arrivals, collision_ids=hits, reference_ids=source.particle_id,
                                        birth_axis=inputs["birth_axis"])
        return dict(result,mode="extracted",attempt=ident,field=parent.result["field"],
                    target_k=parent.result["target_k"],scale=s,
                    tof_s=arrivals.tof_s()[arrivals.event_rows_in_birth_order()].tolist(),**asdict(focus))

    protocol = load(base/"0870/tracing_protocol.json")
    surfaces = observation_planes(protocol, s)
    arm = protocol["mirror_turn"]
    aperture = np.asarray([arm["arm_aperture_mm"][k] for k in ("x_mm","y_mm")])*.001*s
    planes = tuple(surfaces.values())
    seed = base/"0870/1_instance_seed.iob"
    carrier = base/"world.pa"
    settings = inputs.get("family", {}).get("settings_v")
    target_k = parent.result["target_k"]
    result.update(target_k=target_k,mode="native",scale=s)
    if stage=="stripe_focus" and list(parent.result["prism_v"])!=inputs["prism_v"]:
        raise ValueError("已调电压与固定条带场不符，需要相符的新场")
    if "executable" not in inputs:
        raise ValueError("新增原生追踪须指定 SIMION 程序")
    options = dict(seed_iob=seed,carrier_pa=carrier,duration_s=inputs["duration_s"],
                   origin_m=np.array(inputs["grid"][0][0])*.001*s,scale=s,
                   max_step_s=inputs["step_s"],regional=True,dependencies=inputs["dependencies"],
                   executable_identity=inputs["executable"][1],program_ids=inputs["programs"])
    def field_regions(voltages):
        return regions(base,stage,voltages,grid=inputs["grid"],field_versions=inputs["field_versions"])

    def evidence(path, field, tracks):
        return dict(result,attempt=path.name,field=str(field[-1]["path"]),
                    dependencies=inputs["dependencies"],
                    terminal=[item.terminal_reason.value for item in tracks])

    def handoff(track):
        limits = arm["mirror_regions"]["positive"]
        return prism.measure_prism_handoff(track.time_s,track.position_m,track.velocity_m_s,
            first_prism_exit=surfaces["first_prism_exit"],negative_mirror_entrance=surfaces["negative_mirror_entrance"],
            second_prism_entry=surfaces["second_prism_entry"],stage=stage,
            second_entry_y_m=np.array(arm["entry_path"][-1]["y_bounds_mm"])*.001*s,
            p2_reference=surfaces["p2_low_field_reference"],p2_aperture_xy_m=aperture,
            positive_mirror_bounds_z_m=np.array([limits["z_min_mm"],limits["z_max_mm"]])*.001*s)

    if stage=="second_prism":
        tuning = inputs["tuning"] or {}
        target = prism.PrismTarget(0,parent.result["target_angle_rad"],
            tuning.get("position_tolerance_m"),tuning.get("angle_tolerance_rad"))
        model = load(base/"asset-0211/physical_model.json")
        polarity = model["prism_transport"]["two_prism_injection_l0"]["voltage_polarity_contract"]
        window = polarity["current_initial_search_window_v"]
        policy = prism.PrismPolicy(tuple(inputs["prism_voltages_v"] or inputs["prism_v"]),(window["prism_1"],window["prism_2"]),
            max_flights=tuning.get("max_flights",1),active_axes=tuple(tuning.get("active_axes",(0,1))))
        field_id = sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
        basis = load(base/inputs["field_versions"][stage]/"cache_manifest.json")["identity"]["basis_namespace"]
        @lru_cache(maxsize=None)
        def response(pair):
            weights = prism.prism_response_weights(
                basis, pair, reference_charge_state=polarity["reference_charge_state_e"])
            return response_settings_v(weights, settings_v=settings if pair == tuple(inputs["prism_v"]) else None)
        response(policy.seed_v)
        def field_for(pair):
            return field_regions(response(pair))

        def request(pair):
            return simion.flight_request(run,source,planes,namespace="mr/"+parent.ref,
                                         regions=field_for(pair),**options)

        def fly(pair, native_request, on_reserve):
            return run.native("fly",*native_request,upstream=parent.ref,on_reserve=on_reserve)

        def analyze(pair,path):
            tracks = simion.read_trajectories(path,source)
            extract(path,source,planes,tracer=simion,tracks=tracks)
            data = evidence(path,field_for(pair),tracks)
            try:
                state = handoff(tracks[0])
            except ValueError as exc:
                return prism.PrismTrial(pair,field_id,"invalid"), dict(data,valid=False,reason=str(exc))
            trial = prism.PrismTrial(pair,field_id,"valid",state.turn_y_m,state.angle_rad)
            return trial,dict(data,prism_v=pair,settings_v=response(pair),
                              angle_error_rad=state.angle_rad-target.angle_rad,**asdict(state))
        decision,data = tune_prism(target,policy,run=run,field_id=field_id,upstream=parent.ref,
                                   request=request,fly=fly,analyze=analyze)
        if data is None or decision.action not in ("measured","qualified"):
            raise ValueError(f"P2 未取得可用测量 {decision}")
        data.update(accepted=prism.accepts_handoff(decision,data["angle_rad"]), qualified=True if decision.action=="qualified" else None)
        return data

    field = field_regions(settings)
    request = simion.flight_request(run,source,planes,namespace="mr",regions=field,**options)
    path,_,tracks = trace(source,run=run,tracer=simion,planes=planes,request=request,
                          with_tracks=True,upstream=parent.ref)
    track = tracks[0]
    result = evidence(path,field,tracks)
    if stage=="first_prism":
        return dict(result,target_angle_rad=parent.result["injection_angle_rad"],**asdict(handoff(track)))
    if stage=="stripe_focus":
        if recent is not None:
            recent.clear()
            recent[path.name] = tracks
        g = geometry.from_physical_model(load(base/"asset-0211/physical_model.json")).scaled(s)
        phase = stripe.phase_from_track(track.time_s,track.position_m,track.velocity_m_s,
                                      target_k=target_k,after_time_s=parent.result["time_s"])
        return dict(result,residual_m=phase.residual_m(turn_y_m=g.drift_length_m,phase_y_m=0),**asdict(phase))


def study(run, base, scale, *, stop_after=None, resume=None, start_from=None,
          step_s=4e-9, duration_s=DURATION_S, tuning=None, field_versions=None, pitch_m=None,
          prism_voltages_v=None, detector_plane=None, detector_offset_m=None):
    config = problem(base,scale,step_s=step_s,duration_s=duration_s,tuning=tuning,field_versions=field_versions,
                     pitch_m=pitch_m,prism_voltages_v=prism_voltages_v,detector_plane=detector_plane, detector_offset_m=detector_offset_m)
    recent = {}

    @lru_cache(maxsize=None)
    def fingerprint(path, stamp):
        digest = run.fingerprint(path)
        if tuple(identity(path)) != stamp:
            raise ValueError(f"读取时输入已变更 {path}")
        return digest

    def identify(path):
        path = Path(path).resolve(strict=True)
        return fingerprint(path,tuple(identity(path)))

    def resolve(stage,config,run,**options):
        return stage_inputs(stage,config,run,identify=identify,**options)

    def measure_stage(stage,inputs,parent,run):
        return measure(stage,inputs,parent,run,recent=recent)
    return operating_point(config,run=run,measure=measure_stage,stage_inputs=resolve,identify=identify,
                           check_inputs=check_archived_inputs,offline_stage="detector_measurement",
                           stop_after=stop_after,resume=resume,start_from=start_from)
