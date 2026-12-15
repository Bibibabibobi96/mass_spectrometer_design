"""对同一冻结装配做无量纲网格相同的两次独立追踪。"""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq

from msdesign import physics, particles
from msdesign.geometry.shapes import ObservationPlane
from msdesign.components.multi_reflection_tof import geometry, mirror, drift, prism, stripe, detector
from msdesign.compute.multi_reflection_tof import operating_point
from msdesign.compute.flight import trace
from msdesign.adapters import simion
from msdesign.adapters.simion.regional import stage_regions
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


def problem(base, scale, *, step_s=4e-9):
    base = Path(base).resolve()
    if scale not in (1.,.6):
        raise ValueError("本次只验证原版和 0.6 倍")
    request = load(base/"run-0853/operating_request.json")
    policy = request["identity"]["request"]["prism_fit"]
    family = load(base/"0870/execution_request.json")["payload"]["regional_voltage_family"]
    if any(family[k]!=v for k,v in policy["reuse_family"].items()):
        raise ValueError("区域场代次不匹配")
    # 大文件进入只读快照时逐一核对，此处只打开小型输入。
    paths = ["asset-0211/physical_model.json","asset-0156/composition_plan.json",
             "run-0853/operating_request.json","run-0855/oa_focus.json","run-0858/mirror.json",
             "run-0860/drift_period.json","0870/tracing_protocol.json","0870/initial_states.parquet",
             "0870/execution_request.json","run-0884/detector_measurement.json","mirror.parquet",
             "0712/cache_manifest.json"]
    return dict(base=str(base),scale=float(scale),step_s=step_s,request=request["run_id"],slow_search_v=[4.,5.,6.,7.],
                family=family,prism_v=policy["initial_voltages_v"],grid=GRID,
                hashes={p:sha256((base/p).read_bytes()).hexdigest() for p in paths})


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
    if inputs != json.loads(json.dumps(problem(base,s,step_s=inputs["step_s"]))):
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
    field = regions(base,stage,settings)
    target_k = parent.result["target_k"]
    result.update(target_k=target_k,mode="native",field=str(field[-1]["path"]),scale=s)
    if stage=="first_prism":
        result.update(target_angle_rad=parent.result["injection_angle_rad"])
    if stage=="second_prism":
        target = prism.PrismTarget(0,parent.result["target_angle_rad"])
        polarity = model["prism_transport"]["two_prism_injection_l0"]["voltage_polarity_contract"]
        window = polarity["current_initial_search_window_v"]
        policy = prism.PrismPolicy(tuple(inputs["prism_v"]),(window["prism_1"],window["prism_2"]))
        field_id = inputs["family"]["generation_sha256"]+f"/{s}"
        decision = prism.choose_prism_trial(target,policy,[],field_id=field_id)
        if decision.action!="fly" or list(decision.voltages_v)!=inputs["prism_v"]:
            raise ValueError("缺少该电压的区域场")
        result.update(prism_v=decision.voltages_v,settings_v=settings)
    # S1/S2 与 TE1 坐标零使用同一场、母群及全程观测，冷读同一次 Fly。
    options = dict(seed_iob=seed,carrier_pa=carrier,source=source,duration_s=1.6341655525637068e-3,
                   origin_m=np.array(GRID[0][0])*.001*s,scale=s,max_step_s=inputs["step_s"],regional=True)
    key = simion.flight_key(run.simion,planes=planes,**options,regions=field,hashes=inputs["hashes"])
    def prepare(work):
        stage_regions(work,field)
        return simion.flight_command(run.simion,work,**options)
    path,obs = trace(source,run=run,key="mr/"+key,prepare=prepare,tracer=simion,planes=planes,
                     upstream=parent.ref)
    tracks = simion.read_trajectories(path,source)
    track = tracks[0]
    result.update(attempt=path.name,terminal=[item.value for item in obs.terminal_reason])
    if stage in ("first_prism","second_prism"):
        limits = arm["mirror_regions"]["positive"]
        handoff = prism.measure_prism_handoff(track.time_s,track.position_m,track.velocity_m_s,
            first_prism_exit_z_m=z["first_prism_exit"],negative_mirror_entrance_z_m=z["negative_mirror_entrance"],
            second_prism_entry_z_m=z["second_prism_entry"],stage=stage,
            second_entry_y_m=np.array(arm["entry_path"][-1]["y_bounds_mm"])*.001*s,
            p2_reference_z_m=z["p2_low_field_reference"],p2_aperture_xy_m=aperture,
            positive_mirror_bounds_z_m=np.array([limits["z_min_mm"],limits["z_max_mm"]])*.001*s)
        if stage=="second_prism":
            trial = prism.PrismTrial(decision.voltages_v,field_id,"valid",handoff.turn_y_m,handoff.angle_rad)
            status = prism.choose_prism_trial(target,policy,[trial],field_id=field_id)
            result.update(accepted=status.action in ("measured","qualified") and handoff.angle_rad>0,
                          angle_error_rad=handoff.angle_rad-target.angle_rad)
        return dict(result,**asdict(handoff))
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


def study(run, base, scale, *, stop_after=None, resume=None, start_from=None, step_s=4e-9):
    return operating_point(problem(base,scale,step_s=step_s),run=run,measure=measure,
                           stop_after=stop_after,resume=resume,start_from=start_from)

