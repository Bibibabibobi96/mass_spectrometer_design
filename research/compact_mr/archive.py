"""Decode only the frozen six-region study and its operating-point evidence."""

from dataclasses import asdict
from pathlib import Path
from types import MappingProxyType

import numpy as np

from msdesign import physics, particles
from msdesign.adapters import simion
from msdesign.adapters.simion.regional import region_files
from msdesign.assemblies.models import return_phase
from msdesign.assemblies.models.prism_injection import HANDOFF_METHOD
from msdesign.compute.dual_stripe_mr_tof import tuning as proposals
from msdesign.geometry.placement import scale_points
from msdesign.physics.quantities import array64, integer, real64, vector
from msdesign.store.codecs.parameters import read_parameters as load
from msdesign.store.codecs.tables import read_archived_columns
from research.compact_mr.geometry import detector_geometry, oa_placement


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


DEFAULT_FIELD_VERSIONS = MappingProxyType(dict(first_prism="0864", second_prism="0712", stripe_focus="0876"))
NATIVE_STAGES = tuple(DEFAULT_FIELD_VERSIONS)
SEED = "0870/1_instance_seed.iob"
CARRIER = "world.pa"
STAGE_FILES = {
    "oa_focus": ("run-0855/oa_focus.json", "0870/initial_states.parquet"),
    "mirror": ("run-0858/mirror.json", "mirror.parquet"),
    "drift_period": ("run-0860/drift_period.json", "asset-0211/physical_model.json"),
}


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


def regions(base, stage, settings, *, grid, field_versions):
    boundary = base/field_versions["first_prism"] if stage == "second_prism" else None
    return region_files(base/field_versions[stage], grid, boundary_dir=boundary, voltages=settings)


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
    if pitch.shape != (len(GRID), 3) or (pitch <= 0).any():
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
    paths = list(STAGE_FILES.get(stage, ()))
    if stage in NATIVE_STAGES or stage == "detector_measurement":
        resolved["extraction_method"] = simion.EXTRACTION_METHOD
    if stage in NATIVE_STAGES:
        resolved["injection_method"] = HANDOFF_METHOD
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
        resolved["dependencies"] = simion.native_inputs(base/SEED,base/CARRIER,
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


def flight_options(base, inputs):
    """Bind the carrier and seed used to identify this archived regional field."""
    if "executable" not in inputs:
        raise ValueError("New flights require a SIMION executable")
    executable, identity = inputs["executable"]
    scale = inputs["scale"]
    return dict(executable=Path(executable), seed_iob=base/SEED, carrier_pa=base/CARRIER,
                duration_s=inputs["duration_s"], origin_m=np.array(inputs["grid"][0][0])*.001*scale, scale=scale,
                max_step_s=inputs["step_s"], regional=True, dependencies=inputs["dependencies"],
                executable_identity=identity, program_ids=inputs["programs"])
