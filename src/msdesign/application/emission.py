"""Installed thermal emission and a first-event estimate on saved electron motion."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..analysis.beam.first_event import Exposure, conditional_contributions
from ..analysis.beam.population import residence
from ..components.electron_emitter import HelicalFilament, PlanarCathode, StraightFilament
from ..components.electron_emitter.emission import thermal_emission
from ..components.ionization_cell import CrossedCell
from ..particles.streams import particle_rng
from ..physics.collisions.ionization import nitrogen_parent_ion
from ..physics.collisions.scattering import scatter
from ..physics.gas import Gas
from ..physics.quantities import integer
from ..physics.species import ATOMIC_MASS_KG, electron
from ..tracing.crossings import sampled_crossings
from ..tracing.motion import checked_tracks
from . import jobs, projects
from .conditions import Plane, Source
from .native import read_native_motion
from .simulation import births, observation_plane


def instances(design):
    parts = getattr(design, "instances", {})
    emitters = (HelicalFilament, PlanarCathode, StraightFilament)
    return ([k for k, (p, _) in parts.items() if isinstance(p, emitters)],
            [k for k, (p, _) in parts.items() if isinstance(p, CrossedCell)])


def _plane(design, cell, name):
    part, pose = design.instances[cell]
    plane = next(p for p in part.planes if p.name == name).placed(pose, instance=cell)
    return Plane(name, tuple(plane.center_m), tuple(plane.normal), plane.radius_m or min(plane.half_widths_m))


def electron_study(design, study, *, emitter, cell, count=48, temperature_k=2700., offset_m=5.e-6,
                   seed=524, time_s=0., duration_s=16.e-9, max_step_s=20.e-12, sample_group="five_turn"):
    """Keep the physical surface and apply the numerical launch offset exactly once."""
    if integer(count) < 1 or study.gas.kind != "vacuum" or study.electric != "electrodes":
        raise ValueError("Select a vacuum electrode study and a positive emission count")
    part, pose = design.instances[emitter]
    sample = thermal_emission(part, range(1, count+1), temperature_k=temperature_k, seed=seed,
                              sample_group=sample_group, time_s=time_s, cohort="emission")
    launch = design.births(emitter, sample.launch(offset_m))
    rows = tuple((int(pid), w, t, *p, *v) for pid, w, t, p, v in zip(
        launch.particle_id, launch.weight, launch.time_s, launch.position_m, launch.velocity_m_s, strict=True))
    origin = dict(emitter=emitter, temperature_k=temperature_k, offset_m=offset_m, sample_group=sample_group,
                  surface_m=pose.position(sample.physical.position_m).tolist(),
                  normals=pose.vector(sample.normals).tolist(), launch_digest=launch.birth_digest)
    source = Source(species_name="electron", mass_u=electron().mass_kg/ATOMIC_MASS_KG, charge_e=-1,
                    weight_kind="relative", shape="table", rows=rows, origin=origin, count=count,
                    seed=seed, cohort=launch.cohort, birth_s=time_s)
    return replace(study, bindings={k:v for k,v in study.bindings.items() if k not in ("source", "plane")},
                   source=source, plane=_plane(design, cell, "electron_exit"), action="trace",
                   duration_s=duration_s, max_step_s=max_step_s, field_step_s=5*max_step_s,
                   particle_times_s=(), analysis={})


def ion_study(design, study, tracks, *, cell, density_m3=1.e19, draws=3, seed=509, max_gap_s=1.2e-10,
              duration_s=1.8e-6, max_step_s=2.e-9, parent_job=""):
    """Cold N2, only first parent ionization. Each sample retains the paired electron state."""
    parents = births(study.resolved(design).source)
    if (parents.species != electron() or parents.state_kind != "birth" or study.gas.kind != "vacuum"
            or study.action != "trace" or integer(draws) < 1):
        raise ValueError("Require prescribed vacuum electron motion and positive draws per parent")
    if study.source.origin.get("launch_digest", parents.birth_digest) != parents.birth_digest:
        raise ValueError("The launch table has changed since emission")
    tracks = checked_tracks(parents, tracks)
    ch = nitrogen_parent_ion(primary_fraction=.5)
    gas = Gas(ch.target, density_m3, 0.)
    part, pose = design.instances[cell]
    region, = part.gas_field(gas, placement=pose, instance=cell).regions
    rows, events = [], []
    for i in np.argsort(parents.particle_id):
        track, weight, start = tracks[i], parents.weight[i], parents.time_s[i]
        if not track.end.complete or track.breaks(max_gap_s).size or track.time_s[0] != start:
            raise ValueError("Require complete uninterrupted tracks from the given electron births")
        if not weight or len(track.time_s) < 2:
            continue
        edges = sorted((t, sign < 0) for face in region.faces for t, _, _, sign in
                       sampled_crossings(track, face, max_bracket_s=max_gap_s))
        visit = residence(window_s=(start, track.time_s[-1]), initially_inside=region.covers(track.position_m[0]),
                          times_s=[t for t, _ in edges], entering=[inside for _, inside in edges])
        if not visit.intervals_s:
            continue
        exposure = Exposure.from_track(track, windows_s=visit.intervals_s, max_gap_s=max_gap_s,
                                       gas=gas, channels=[ch])
        if not np.any(exposure.depth):
            continue
        rng = particle_rng(seed, track.particle_id, "pair", sample_group="thin-gas")
        q = (np.arange(draws)+rng.random(draws))/draws
        times, weights = exposure.conditional(0, q, parent_weight=weight)
        for t, w in zip(times, weights, strict=True):
            state = track.state_at(t, max_gap_s=max_gap_s)
            if not region.covers(state.position_m):
                raise ValueError("Sample outside the installed gas region")
            event = scatter(ch, state.velocity_m_s, gas.velocity_m_s, rng)
            (ion, v), (_, secondary) = event.products
            pid = len(rows)+1
            rows.append((pid, w, t, *state.position_m, *v))
            events.append(dict(ion_id=pid, parent_id=int(track.particle_id), primary_m_s=event.primary_m_s,
                               secondary_m_s=secondary))
    if not rows:
        raise ValueError("No nonzero first-ionization probability in the recorded gas visits")
    origin = dict(cell=cell, parent_job=parent_job, trial=tracks[0].origin.trial, parents=parents.birth_digest,
                  density_m3=density_m3, draws=draws, max_gap_s=max_gap_s, channel=ch.model,
                  primary_fraction=ch.primary_fraction, events=events)
    source = Source(species_name=ion.kind, mass_u=ion.mass_kg/ATOMIC_MASS_KG, charge_e=1,
                    shape="table", rows=tuple(rows), state_kind="secondary", cohort="conditional",
                    seed=seed, count=len(rows), weight_kind="importance", origin=origin,
                    weight_basis="Cold N2 first parent ionization on recorded electron motion")
    origin["product_digest"] = births(source).birth_digest
    return replace(study, bindings={k:v for k,v in study.bindings.items() if k not in ("source", "plane")},
                   source=source, plane=_plane(design, cell, "ion_exit"), action="trace",
                   duration_s=duration_s, max_step_s=max_step_s, field_step_s=5*max_step_s,
                   particle_times_s=(), analysis={})


def from_job(folder, record, **samples):
    """Read one complete trial and keep its geometry, field settings and experiment clock."""
    folder = Path(folder)
    snapshot = jobs.snapshot(folder)
    design, _, study, search = projects.inputs(snapshot)
    if search or study.backend == "reference" or not projects.matches(record, snapshot):
        raise ValueError("Open the inputs of the selected native electron trace first")
    trial = Path(jobs.result(folder, only=("work",))["work"]).name
    raw = read_native_motion(folder/"native", trial, births(study.resolved(design).source), (), backend=study.backend)
    return ion_study(design, study, raw["tracks"], parent_job=folder.name, **samples)


def contributions(parents, ions, selected_ids):
    """Keep all emitted parents in the denominator, including those outside the interaction volume."""
    population, products = births(parents), births(ions)
    if population.birth_digest != ions.origin.get("parents") or products.birth_digest != ions.origin.get("product_digest"):
        raise ValueError("Different electron or product population")
    mapping = {e["ion_id"]: e["parent_id"] for e in ions.origin["events"]}
    return conditional_contributions(population, products, parent_by_id=mapping,
                                     selected_ids=selected_ids)/population.weight.sum()


def extraction(folder):
    """Positive crossings through the installed exit, weighted per original emitted electron."""
    folder = Path(folder)
    record = jobs.snapshot(folder)
    design, _, study, search = projects.inputs(record)
    study = study.resolved(design)
    source = study.source
    origin = source.origin
    parent = next((p for p in jobs.folders(folder.parent.parent) if p.name == origin.get("parent_job")), None)
    if parent is None or search or study.action != "trace":
        raise ValueError("Select the completed ion trace with its original electron job available")
    original = jobs.snapshot(parent)
    parent_design, _, prior, _ = projects.inputs(original)
    prior = prior.resolved(parent_design)
    plane = _plane(design, origin["cell"], "ion_exit")
    if (record["design"] != original["design"] or study.backend != prior.backend or study.magnet != prior.magnet
            or record["conditions"][record["active"]]["drives"] != original["conditions"][original["active"]]["drives"]
            or study.plane.direction != 1 or observation_plane(study) != observation_plane(replace(study, plane=plane))
            or Path(jobs.result(parent, only=("work",))["work"]).name != origin["trial"]):
        raise ValueError("Require the same installation, fields, electron trial and positive extraction aperture")
    ids = jobs.result(folder, only=("hit_id",))["hit_id"]
    return len(ids), contributions(prior.source, source, ids)
