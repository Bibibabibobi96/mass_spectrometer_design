"""Compare the original and scaled MR designs using the archived operating conditions."""
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from msdesign.adapters import simion
from msdesign.adapters.simion import trajectories
from msdesign.adapters.simion.regional import response_settings_v
from msdesign.analysis.beam.passage import terminal_counts
from msdesign.assemblies.assembly import Assembly
from msdesign.assemblies.models import isochronous_drift as drift, mirror_period, return_detection
from msdesign.assemblies.models.prism_injection import measure_prism_handoff, prism_response_weights
from msdesign.assemblies.models.return_phase import stripe_passage
from msdesign.compute.dual_stripe_mr_tof import operating_point, tune_prism, tuning as proposals
from msdesign.compute.dual_stripe_mr_tof.operating import evaluate_prism
from msdesign.compute.flight import extract, trace
from msdesign.geometry.shapes import ObservationPlane
from msdesign.physics.kinematics import kinetic_energy_j
from msdesign.store.assets import input_reader
from msdesign.store.codecs.parameters import read_parameters as load
from msdesign.store.workpoints import digest
from research.compact_mr import archive, geometry
from research.compact_mr.theory import mirror_axis


def _analytic(stage, inputs, parent, result):
    base, s = Path(inputs["base"]), inputs["scale"]
    if stage=="oa_focus":
        source = archive.release(base, s)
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
    if stage in archive.NATIVE_STAGES:
        return _native(stage, inputs, parent, run, recent, result)
    if stage != "detector_measurement":
        return _analytic(stage, inputs, parent, result)

    s = inputs["scale"]
    source = archive.release(Path(inputs["base"]), s)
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
    source = archive.release(base, s)
    reference, = source.rows_for([inputs["reference_id"]], coverage="subset")
    protocol = load(base/"0870/tracing_protocol.json")
    planes, handoff = geometry.prism_geometry(protocol, s, reference_id=inputs["reference_id"])
    settings = inputs.get("family", {}).get("settings_v")
    target_k = parent.result["target_k"]
    result.update(target_k=target_k,mode="native",scale=s)
    if stage=="stripe_focus" and tuple(parent.result["prism_v"]) != tuple(inputs["prism_v"]):
        raise ValueError("Tuned voltage requires a matching stripe field")
    options = archive.flight_options(base, inputs)

    def field_regions(voltages):
        return archive.regions(base, stage, voltages, grid=inputs["grid"], field_versions=inputs["field_versions"])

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
        baseline_v, endpoints_v = archive.historical_prism_basis(basis, instance="mr_entry")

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

        def analyze(pair, path):
            trial, observation, details = evaluate_prism(
                path, source, reader=trajectories, planes=planes, reference_id=inputs["reference_id"],
                handoff=handoff, voltages_v=pair, field_id=field_id)
            voltages = response(pair)
            data = evidence(path, field_regions(voltages), observation)
            return trial, dict(data, prism_v=pair, settings_v=voltages, **details)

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
    if stage == "first_prism":
        entry = measure_prism_handoff(track, stage=stage, **handoff)
        return dict(result, target_angle_rad=parent.result["injection_angle_rad"], **asdict(entry))

    design = geometry.from_physical_model(load(base/"asset-0211/physical_model.json")).scaled(s)
    mirrors = Assembly(design.mirror_mounts()).layout("mr").electrode_geometry
    entry, path = stripe_passage(track, target_k=target_k, handoff=handoff, geometry=mirrors)
    phase = path.stripe_phase()
    if recent is not None:
        recent.clear()
        recent[flight.work.name] = flight.tracks
    return dict(result, entry=asdict(entry), **asdict(phase),
                residual_m=phase.residual_m(turn_y_m=design.drift_length_m, phase_y_m=0))


def study(run, base, scale, *, executable=None, stop_after=None, resume=None, start_from=None,
          step_s=4e-9, duration_s=archive.DURATION_S, tuning=None, field_versions=None, pitch_m=None,
          prism_voltages_v=None, detector_plane=None, detector_offset_m=None):
    config = archive.problem(base, scale, step_s=step_s, duration_s=duration_s, tuning=tuning,
                             field_versions=field_versions, pitch_m=pitch_m, prism_voltages_v=prism_voltages_v,
                             detector_plane=detector_plane, detector_offset_m=detector_offset_m)
    recent = {}

    identify = input_reader(run.inputs.identify)

    def resolve(stage, config, **options):
        return archive.stage_inputs(stage, config, identify=identify, executable=executable, **options)

    def measure_stage(stage, inputs, parent, previous_work):
        native = run if stage in archive.NATIVE_STAGES else None
        return measure(stage, inputs, parent, previous_work, run=native, recent=recent)
    return operating_point(config,root=run.root,measure=measure_stage,stage_inputs=resolve,identify=identify,
                           check_inputs=archive.check_archived_inputs,offline_stage="detector_measurement",
                           stop_after=stop_after,resume=resume,start_from=start_from)
