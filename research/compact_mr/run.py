"""对同一冻结装配做无量纲网格相同的两次独立追踪。"""
from dataclasses import asdict
from msdesign.store.assets import fingerprint
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq

from msdesign import physics, particles
from msdesign.geometry.shapes import ObservationPlane
from msdesign.components.multi_reflection_tof import geometry, mirror, drift, prism, stripe, detector
from msdesign.compute.multi_reflection_tof import operating_point, tune_prism
from msdesign.compute.flight import trace
from msdesign.adapters import simion
from msdesign.tracing.terminal import TerminalReason


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


# 冻结工况六区，原点、格距、点数、有效框 (|x|上限,y下上界,z下上界)，单位 mm。
GRID = [
    ((0,-162,-360),(.5,1,.5),(181,641,1441),None),
    ((0,-146,98),(.5,.5,.5),(39,1217,463),(18,-145,461,131.5,328)),
    ((0,-146,42.5),(.5,2,.5),(39,305,245),(18,-142,458,72,131.5)),
    ((0,-82,-104),(.5,2,.5),(33,239,411),(15,-78,390,-72,72)),
    ((0,-146,-164.5),(.5,2,.5),(39,305,245),(18,-142,458,-131.5,-72)),
    ((0,-146,-329),(.5,.5,.5),(39,1217,463),(18,-145,461,-328,-131.5)),
]


def regions(base, stage, settings):
    result = []
    for i in (1,2,3,4,5,0):
        origin,pitch,size,box = GRID[i]
        region = dict(origin=origin,pitch=pitch,size=size)
        if box:
            region["box"] = box
        if stage == "second_prism":
            name = f"window_{i-1}" if i else "parent"
            region.update(path=base/"0712"/(name+".pa0"),volts=settings,
                          boundary=base/"0864"/f"{i}.pa")
        else:
            field = "0864" if stage=="first_prism" else "0876"
            region.update(path=base/field/f"{i}.pa")
        result.append(region)
    return result


def problem(base, scale, *, step_s=4e-9, tuning=None):
    base = Path(base).resolve()
    if scale not in (1.,.6):
        raise ValueError("本次只验证原版和 0.6 倍")
    request = load(base/"run-0853/operating_request.json")
    policy = request["identity"]["request"]["prism_fit"]
    family = load(base/"0870/execution_request.json")["payload"]["regional_voltage_family"]
    if any(family[k]!=v for k,v in policy["reuse_family"].items()):
        raise ValueError("区域场代次不匹配")
    native = {}
    for stage in ("first_prism","second_prism","stripe_focus"):
        native.update(simion.native_inputs(base/"0870/1_instance_seed.iob",base/"world.pa",
                      regions=regions(base,stage,family["settings_v"])))
    paths = ["asset-0211/physical_model.json","asset-0156/composition_plan.json",
             "run-0853/operating_request.json","run-0855/oa_focus.json","run-0858/mirror.json",
             "run-0860/drift_period.json","0870/tracing_protocol.json","0870/initial_states.parquet",
             "0870/execution_request.json","run-0884/detector_measurement.json","mirror.parquet",
             "0712/cache_manifest.json"]
    return dict(base=str(base),scale=float(scale),step_s=step_s,request=request["run_id"],slow_search_v=[4.,5.,6.,7.],
                family=family,prism_v=policy["initial_voltages_v"],grid=GRID,
                hashes={p:fingerprint(base/p) for p in paths},native=native,
                programs=simion.programs(True),tuning=tuning)


def release(base, scale):
    table = pq.read_table(base/"0870/initial_states.parquet").to_pydict()
    species = physics.ion(524,1)
    if not np.allclose(table["mass_kg"],species.mass_kg,atol=0,rtol=1e-14) or set(table["charge_state"])!={1}:
        raise ValueError("不匹配的 OA 物种")
    return particles.particle_release(species=species,particle_id=table["particle_id"],
        weight=table["weight"],time_s=table["time_s"],velocity_m_s=table["velocity_m_s"],
        position_m=geometry.scale_points(table["position_m"],factor=scale))


def measure(stage, inputs, parent, run):
    base, s = Path(inputs["base"]),inputs["scale"]
    if inputs != json.loads(json.dumps(problem(base,s,step_s=inputs["step_s"],tuning=inputs["tuning"]))):
        raise ValueError("冻结输入已改变")
    model = load(base/"asset-0211/physical_model.json")
    g = geometry.from_physical_model(model).scaled(s)
    source = release(base,s)
    result = dict(valid=True,accepted=True,qualified=None)
    if stage=="oa_focus":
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

    protocol = load(base/"0870/tracing_protocol.json")
    z = {name:row["center_mm"][2]*.001*s for name,row in protocol["plane_observation_authority"].items()}
    arm = protocol["mirror_turn"]
    aperture = np.asarray([arm["arm_aperture_mm"][k] for k in ("x_mm","y_mm")])*.001*s
    planes = [ObservationPlane(name,value,"mr_entry") for name,value in z.items()]
    face = load(base/"run-0884/detector_measurement.json")["incident_plane"]
    planes.append(ObservationPlane(face["surface_id"],face["center_mm"][2]*.001*s,"mr_entry",
        center_m=tuple(np.array(face["center_mm"][:2])*.001*s),
        half_widths_m=tuple(np.array(face["rectangle"]["half_widths_mm"])*.001*s)))
    seed = base/"0870/1_instance_seed.iob"
    carrier = base/"world.pa"
    settings = inputs["family"]["settings_v"]
    target_k = parent.result["target_k"]
    result.update(target_k=target_k,mode="native",scale=s)
    if stage=="stripe_focus" and list(parent.result["prism_v"])!=inputs["prism_v"]:
        raise ValueError("已调电压与固定条带场不符，需要相符的新场")
    options = dict(seed_iob=seed,carrier_pa=carrier,duration_s=1.6341655525637068e-3,
                   origin_m=np.array(GRID[0][0])*.001*s,scale=s,max_step_s=inputs["step_s"],regional=True)
    def evidence(path, field, tracks):
        deps = simion.native_inputs(seed,carrier,regions=field)
        return dict(result,attempt=path.name,field=str(field[-1]["path"]),dependencies=deps,
                    terminal=[item.terminal_reason.value for item in tracks])

    def handoff(track):
        limits = arm["mirror_regions"]["positive"]
        return prism.measure_prism_handoff(track.time_s,track.position_m,track.velocity_m_s,
            first_prism_exit_z_m=z["first_prism_exit"],negative_mirror_entrance_z_m=z["negative_mirror_entrance"],
            second_prism_entry_z_m=z["second_prism_entry"],stage=stage,
            second_entry_y_m=np.array(arm["entry_path"][-1]["y_bounds_mm"])*.001*s,
            p2_reference_z_m=z["p2_low_field_reference"],p2_aperture_xy_m=aperture,
            positive_mirror_bounds_z_m=np.array([limits["z_min_mm"],limits["z_max_mm"]])*.001*s)

    if stage=="second_prism":
        tuning = inputs["tuning"] or {}
        target = prism.PrismTarget(0,parent.result["target_angle_rad"],
            tuning.get("position_tolerance_m"),tuning.get("angle_tolerance_rad"))
        polarity = model["prism_transport"]["two_prism_injection_l0"]["voltage_polarity_contract"]
        window = polarity["current_initial_search_window_v"]
        policy = prism.PrismPolicy(tuple(inputs["prism_v"]),(window["prism_1"],window["prism_2"]),
            max_flights=tuning.get("max_flights",1),active_axes=tuple(tuning.get("active_axes",(0,1))))
        field_id = inputs["family"]["generation_sha256"]+f"/{s}"
        basis = load(base/"0712/cache_manifest.json")["identity"]["basis_namespace"]
        def response(pair):
            return prism.prism_response_settings(basis,pair,reference_charge_state=polarity["reference_charge_state_e"],
                   settings_v=settings if pair==policy.seed_v else None)
        response(policy.seed_v)
        def args(pair):
            return dict(namespace="mr/"+parent.ref,regions=regions(base,stage,response(pair)),**options)
        def key(pair):
            return simion.flight_request(run,source,planes,**args(pair))[0]
        def fly(pair):
            return trace(source,run=run,tracer=simion,planes=planes,upstream=parent.ref,**args(pair))[0]
        def analyze(pair,path):
            tracks = simion.read_trajectories(path,source)
            data = evidence(path,args(pair)["regions"],tracks)
            try:
                state = handoff(tracks[0])
            except ValueError as exc:
                return prism.PrismTrial(pair,field_id,"invalid"), dict(data,valid=False,reason=str(exc))
            trial = prism.PrismTrial(pair,field_id,"valid",state.turn_y_m,state.angle_rad)
            return trial,dict(data,prism_v=pair,settings_v=response(pair),
                              angle_error_rad=state.angle_rad-target.angle_rad,**asdict(state))
        decision,data = tune_prism(target,policy,run=run,field_id=field_id,upstream=parent.ref,
                                   key=key,fly=fly,analyze=analyze)
        if data is None or decision.action not in ("measured","qualified"):
            raise ValueError(f"P2 未取得可用测量 {decision}")
        data.update(accepted=prism.accepts_handoff(decision,data["angle_rad"]), qualified=True if decision.action=="qualified" else None)
        return data

    field = regions(base,stage,settings)
    path,obs = trace(source,run=run,tracer=simion,planes=planes,namespace="mr",
                     upstream=parent.ref,regions=field,**options)
    tracks = simion.read_trajectories(path,source)
    track = tracks[0]
    result = evidence(path,field,tracks)
    if stage=="first_prism":
        return dict(result,target_angle_rad=parent.result["injection_angle_rad"],**asdict(handoff(track)))
    if stage=="stripe_focus":
        phase = stripe.phase_from_track(track.time_s,track.position_m,track.velocity_m_s,
                                      target_k=target_k,after_time_s=parent.result["time_s"])
        return dict(result,residual_m=phase.residual_m(turn_y_m=g.drift_length_m,phase_y_m=0),**asdict(phase))
    arrivals = obs.select(plane=planes[-1],direction=-1)
    hits = [t.particle_id for t in tracks if t.terminal_reason==TerminalReason.COLLISION
            and planes[-1].contains(t.position_m[-1])
            and abs(t.position_m[-1,2]-planes[-1].z_m+face["offset_mm"]*.001*s)<1e-8]
    detector_result = detector.detector_focus(source,zip(arrivals.particle_id,arrivals.time_s),
        collision_ids=hits,reference_ids=source.particle_id.tolist(),coverage_complete=obs.complete)
    return dict(result,tof_s=arrivals.tof_s(source).tolist(),**asdict(detector_result))


def study(run, base, scale, *, stop_after=None, resume=None, start_from=None, step_s=4e-9, tuning=None):
    return operating_point(problem(base,scale,step_s=step_s,tuning=tuning),run=run,measure=measure,
                           stop_after=stop_after,resume=resume,start_from=start_from)

