from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from msdesign.components.ionization_cell.ionization import (
    PrimaryLoss, PrimaryStudy, example_tube,
)
from msdesign.assemblies.designs.wehnelt_gun.design import GunBias, example_gun, transverse, wehnelt_gun
from msdesign.assemblies.models.electron_optics import utilization
from msdesign.components.electron_emitter import HelicalFilament
from msdesign.components.electron_emitter.emission import thermal_emission
from msdesign.physics import ELEMENTARY_CHARGE_C, electron


def test_cold_reopen_stages_and_tube(tmp_path):
    from pathlib import Path
    from msdesign.model_io import Contents, open_model, save_model
    from msdesign.model_io.model import document, restore

    reference = example_gun()
    moved = replace(reference.design, center_z_m=.001)
    gun = replace(reference, design=moved, temperature_k=2400., bias=GunBias(0., -.5, 83.))
    tube = example_tube()
    emitted = thermal_emission(gun.design.emitter, [5, 8], temperature_k=2400., seed=2, sample_group="cold")
    models = tmp_path / "source.msd.json"
    save_model(models, Contents(dict(gun=gun, tube=tube, physical=emitted, births=emitted.launch(1e-6))))
    cold_dir = tmp_path / "independent"
    cold_dir.mkdir()
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from msdesign.model_io import inspect_model
import numpy as np
directory = inspect_model(sys.argv[2])
assert directory.items["gun"] == ("gun_setup", 2)
assert "msdesign.components" not in sys.modules and "msdesign.assemblies" not in sys.modules
model = directory.read(("gun",)).items["gun"]
assert model.design.assembly.instances["emitter"][1].translation_m[2] == .001
assert model.drives.voltages_v(0.)["optics", "anode"] == 83.
assert not any(m.startswith(("msdesign.components.ionization_cell", "msdesign.components.electron_emitter.emission",
                            "msdesign.analysis", "msdesign.tracing", "msdesign.adapters")) for m in sys.modules)
items = directory.read(("tube", "physical", "births")).items
assert model.design.emitter.turns == 5 and model.design.optics.anode.gap_m == 0.012
assert model.design.emitter.material == "tungsten" and model.bias.anode == 83.
assert model.emission_conditions()[1] == 2400.
tube = items["tube"]
assert tube.independent_source().release_radius_m < tube.design.entrance_radius_m < tube.design.bore_radius_m
physical, births = items["physical"], items["births"]
assert np.array_equal(physical.launch(1e-6).position_m, births.position_m)
assert not np.array_equal(physical.physical.position_m, births.position_m)
assert births.particle_id.tolist() == [5, 8]
"""
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-I", "-c", program, str(src), str(models)], cwd=cold_dir, check=True)
    complete = open_model(models).items["gun"]
    biased = replace(complete, temperature_k=None)
    bare = replace(biased, bias=None)
    with pytest.raises(ValueError, match="(?i)potential"):
        bare.emission_conditions()
    with pytest.raises(ValueError, match="(?i)potential"):
        replace(bare, bias={"anode": 83.})
    with pytest.raises(ValueError, match="(?i)temperature"):
        biased.emission_conditions()
    assert replace(biased, temperature_k=2400.) == complete == gun
    assert biased.design is bare.design is complete.design and bare.drives is None
    assert reference.design.center_z_m == .0009
    from msdesign.assemblies.assembly import design_inputs, geometry_only
    from msdesign.physics.parameters import parameters
    assert {info["unit"] for _, _, info in parameters(gun.bias)} == {"V"}
    assert dict((k, meta["unit"]) for k, _, meta in parameters(tube))["neutral_density_m3"] == "1/m³"
    assert geometry_only(gun).emitter.material is None and geometry_only(gun).center_z_m == .001
    assert design_inputs(tube) == (tube.design, tube.channels("part"))
    with pytest.raises(ValueError, match="already"):
        design_inputs(gun, tube.drives)
    for model, extra in ((gun, "species"), (tube, "secondary_electron")):
        altered = document(model)
        altered["definitions"]["model"]["data"][extra] = True
        with pytest.raises(ValueError, match="Unexpected"):
            restore(altered)


def test_measured_sweep_bounds_in_native_domains():
    from msdesign.adapters.comsol.drive import _inputs
    from msdesign.adapters.comsol.geometry import projection
    from msdesign.fields.drive import StaticDrive
    from msdesign.fields.wiring import DriveTable
    from msdesign.geometry.electrodes import ElectrodeSet, members

    gun = example_gun()
    geo = gun.design.assembly.layout("beam").electrode_geometry
    keys = [(k, e.group) for k, e in members(geo)]
    drive = DriveTable({key: StaticDrive(0.) for key in keys})
    box = np.array([[-.55,-.35,.55],[.55,.35,1.25]]) * 1e-3
    shape, _ = projection(geo, measurements={keys[0]: (box, 7.443774456667404e-11)})
    src = gun.design.assembly.births("emitter", thermal_emission(
        gun.design.emitter, [7], temperature_k=gun.temperature_k, seed=524, sample_group="mesh").physical)
    lo = np.array([-.009, -.009, -.001])
    args = (geo, drive, src, (lo, [.009,.009,.017]), 4, [[0,0,.005]], [0,1e-9], 1e-10)
    assert _inputs(*args, shape=shape)["wall0"] == "emitter/filament"
    with pytest.raises(ValueError, match="(?i)domain"):
        _inputs(*args, shape=dict(shape, **{"b0.bounds": "-.01 .01 -.01 .01 0 .002"}))


def test_wire_pitch_and_installed_pa_bounds(tmp_path):
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import export_stl
    import sys
    from msdesign.adapters.simion import basis_request
    from msdesign.store.assets import Inputs
    from msdesign.adapters.simion.geometry import stl_gem
    from msdesign.geometry.electrodes import ElectrodeSet
    from msdesign.store.assets import fingerprint

    gun = example_gun()
    optics = replace(gun.design.optics, wehnelt_radius_m=.0018,
                     anode=replace(gun.design.optics.anode, radius_m=.0018, gap_m=.0009))
    gun = replace(gun, design=replace(gun.design, optics=optics))
    geo = gun.design.assembly.layout("beam").electrode_geometry
    precision = dict(deflection_m=1e-6, angle_rad=.12)
    folder = export_stl(geo, tmp_path/"gun", **precision)
    lo = np.array([-.009, -.009, -.001])
    options = dict(identify=fingerprint, origin_m=lo, extent_m=(.018,)*3, surface="fractional",
                   ideal_grids=(), **precision)
    coarse = stl_gem(geo, folder, pitch_m=2*gun.design.emitter.wire_radius_m, **options)
    with pytest.raises(ValueError, match="sweep diameter"):
        basis_request(Inputs(), coarse, 1e-7, executable=sys.executable, namespace="test")
    fine = stl_gem(geo, folder, pitch_m=25e-6, **options)
    rows = json.loads((folder/"geometry.json").read_text())["members"]
    # The mesher caches a larger box. It must not change the measured solid.
    np.testing.assert_allclose(rows[1]["bounds_m"], gun.design.optics.electrodes[0].body.bounds_m, atol=1e-9, rtol=0)
    owners = json.loads(fine.gem.split("; msdesign owners ")[1])
    assert owners[0][4:] == (np.array(rows[0]["bounds_m"])-lo).tolist()
    assert fine.gem.startswith("pa_define")
    from msdesign.geometry.extent import Extent
    from msdesign.adapters.simion.grid import array_spec, mesh_collision_request

    win = Extent((-.0008, -.0008, .0001), (.0008, .0008, .0017))
    local = stl_gem(geo, folder, pitch_m=10e-6, **dict(options, surface="none", window=win))
    assert local.problem == fine.problem and local.origin_m == win.low_m
    assert array_spec(local)[2] == (161, 161, 161)
    with pytest.raises(ValueError, match="collision only"):
        local.require_field_support()
    with pytest.raises(ValueError, match="nodal"):
        mesh_collision_request(None, fine, executable=sys.executable)
    request, _ = basis_request(Inputs(), fine, 1e-7, executable=sys.executable, namespace="test")
    request.prepare(tmp_path)
    meta = json.loads((tmp_path/"field.json").read_text())
    assert meta["problem"] == local.problem and meta["shape"] == [721]*3
    assert meta["origin_m"] == lo.tolist() and meta["surface"] == "fractional"


def test_gun_release_and_ei_probability_and_counting():
    gun = example_gun()
    optics = gun.design.optics
    cup, anode = optics.electrodes
    square_cup, unchanged = replace(optics, chamfer_m=0.).electrodes
    assert square_cup != cup and unchanged == anode
    unchanged, square_anode = replace(optics, anode=replace(optics.anode, chamfer_m=0.)).electrodes
    assert unchanged == cup and square_anode != anode
    assert square_cup.body.contains((.00101, 0., .00199)) and not cup.body.contains((.00101, 0., .00199))
    assert square_anode.body.contains((.00151, 0., .01401)) and not anode.body.contains((.00151, 0., .01401))
    for part, size in ((optics, -1e-6), (optics.anode, optics.anode.thickness_m/2)):
        with pytest.raises(ValueError, match="chamfer"):
            replace(part, chamfer_m=size)
    assert replace(gun.design.emitter, turns=np.int32(5)) == gun.design.emitter
    for turns in (True, 5.):
        with pytest.raises(ValueError):
            replace(gun.design.emitter, turns=turns)
    with pytest.raises(ValueError):
        replace(gun, temperature_k=True)
    release = thermal_emission(gun.design.emitter, range(50000), temperature_k=gun.temperature_k, seed=998, sample_group="thermal", time_s=3e-7).physical
    assert release.species == electron()
    assert np.all(release.time_s == 3e-7)
    energy_j = 0.5 * electron().mass_kg * np.sum(release.velocity_m_s ** 2, axis=1)
    assert energy_j.mean() == pytest.approx(2 * 1.380649e-23 * gun.temperature_k, rel=0.02)
    # Reconstruct the nearest point of the helix from positions alone.
    g = gun.design.emitter
    pose = transverse(g)
    x, y, z = pose.position(release.position_m).T
    z = z - pose.translation_m[2]
    slope = g.pitch_m/(2*np.pi)
    theta = np.arctan2(z, y)
    theta += 2*np.pi*np.rint((x/slope-theta)/(2*np.pi))
    for _ in range(4):
        residual = slope*(x-slope*theta)+g.coil_radius_m*(z*np.cos(theta)-y*np.sin(theta))
        theta += residual/(slope**2+g.coil_radius_m*(y*np.cos(theta)+z*np.sin(theta)))
    axis = g.path.position_m(theta/(2*np.pi)+g.turns/2)
    normal = (release.position_m-axis)/g.wire_radius_m
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-10)
    v = release.velocity_m_s/np.sqrt(1.380649e-23*gun.temperature_k/electron().mass_kg)
    vn = np.sum(normal*v, axis=1)
    assert np.all(vn > 0) and np.mean(vn**2) == pytest.approx(2., rel=.02)
    assert np.mean(vn < 1.) == pytest.approx(1.-np.exp(-.5), abs=.009)
    assert np.mean(np.sum(v**2, axis=1)-vn**2) == pytest.approx(2., rel=.02)
    sample = thermal_emission(gun.design.emitter, range(3), temperature_k=gun.temperature_k, seed=998, sample_group="thermal").physical
    lifted = thermal_emission(gun.design.emitter, range(3), temperature_k=gun.temperature_k, seed=998, sample_group="thermal").launch(2e-6)
    np.testing.assert_allclose(lifted.position_m-sample.position_m, 2e-6*normal[:3], atol=1e-16)
    np.testing.assert_array_equal(lifted.velocity_m_s, sample.velocity_m_s)
    for offset in (-1e-6, g.pitch_m/2-g.wire_radius_m):
        with pytest.raises(ValueError):
            thermal_emission(gun.design.emitter, [0], temperature_k=gun.temperature_k, seed=998, sample_group="thermal").launch(offset)
    close = transverse(g, center_z_m=.001149)
    with pytest.raises(ValueError, match="(?i)cup"):
        wehnelt_gun(g, gun.design.optics, placement=close, clearance_m=2e-6)
    sample = replace(sample, weight=np.array([2., 4., 1.]))
    collected = utilization(sample, {0: "collected", 1: "flying", 2: "collected"},
                                {0: 70 * ELEMENTARY_CHARGE_C, 2: 80 * ELEMENTARY_CHARGE_C})
    assert collected["collection_fraction"] == pytest.approx(3 / 7)
    assert collected["population"] == (3, 7.)
    assert collected["usable_fraction"] == pytest.approx(2 / 7)
    assert utilization(sample, collected["terminal"],
                           {0: 70 * ELEMENTARY_CHARGE_C, 2: 80 * ELEMENTARY_CHARGE_C},
                           usable_energy_window_j=(75 * ELEMENTARY_CHARGE_C, 85 * ELEMENTARY_CHARGE_C)
                           )["usable_fraction"] == pytest.approx(1 / 7)
    with pytest.raises(ValueError, match="(?i)population"):
        utilization(sample, {0: "collected"}, {0: 70 * ELEMENTARY_CHARGE_C})
    with pytest.raises(ValueError):
        utilization(sample, collected["terminal"], {0: True, 2: 0.})
    assert utilization(sample, {0: "escaped", 1: "flying", 2: "escaped"}, {})["usable_fraction"] == 0.

    tube = example_tube()
    assert replace(tube.source, release_speed_m_s=np.float32(10000)).initial_energy_j == tube.source.initial_energy_j
    assert tube.source.initial_energy_j / ELEMENTARY_CHARGE_C == pytest.approx(0.0002842815)
    assert tube.first_event_probability() == pytest.approx(0.01980132669)
    assert tube.first_event_probability(0.2) == pytest.approx(0.03921056085)
    assert replace(tube, neutral_density_m3=2e19).first_event_probability() == pytest.approx(0.03921056085)
    assert replace(tube, neutral_density_m3=0).first_event_probability() == 0

    incoming = tube.source.release(range(2), seed=997, sample_group="primary")
    assert np.all(np.hypot(*incoming.position_m[:, :2].T) < tube.source.release_radius_m)
    assert np.array_equal(incoming.velocity_m_s[:, 2], [10000., 10000.])
    incoming = replace(incoming, weight=np.array([3., 1.]))
    event = PrimaryLoss(0, 1e-7, (0, 0, 0.05), 40 * ELEMENTARY_CHARGE_C,
                            25 * ELEMENTARY_CHARGE_C, True)
    with pytest.raises(ValueError):
        replace(event, ionized=1)
    second = replace(event, time_s=2e-7, energy_before_j=25 * ELEMENTARY_CHARGE_C,
                     energy_after_j=10 * ELEMENTARY_CHARGE_C)
    terminal = {0: "collected", 1: "flying"}
    report = tube.summarize(incoming, [event, second], terminal)
    assert (report["collisions"], report["ionizations"], report["ionizing_parents"]) == (2, 2, 1)
    assert report["weighted_yield"] == 1.5
    assert report["population"] == (2, 4.)
    assert report["weighted_ionizing_parent_fraction"] == 0.75
    assert report["extractable_ions"] is None
    assert report["terminal"] == terminal
    with pytest.raises(ValueError, match="threshold"):
        tube.summarize(incoming, [replace(event, energy_before_j=1e-20)], terminal)
    with pytest.raises(ValueError, match="bore"):
        tube.summarize(incoming, [replace(event, position_m=(0.01, 0, 0.05))], terminal)
    with pytest.raises(ValueError, match="nonzero gas"):
        replace(tube, neutral_density_m3=0).summarize(incoming, [event], terminal)
    with pytest.raises(ValueError, match="(?i)population"):
        tube.summarize(incoming, [], {})
    assert tube.summarize(thermal_emission(gun.design.emitter, [], temperature_k=gun.temperature_k, seed=0, sample_group="empty").physical, [], {})["weighted_yield"] is None


@pytest.mark.parametrize("emit", [lambda *a, **k: thermal_emission(HelicalFilament(), *a, temperature_k=2700., **k).physical,
                                  example_tube().source.release])
def test_source_draws_are_independent_of_splitting_and_order(emit):
    with pytest.raises(ValueError, match="(?i)sample group"):
        emit([], seed=998, sample_group="")
    pids = [2**53 + 1, 0, -5, 2**53, 12]
    original = emit(pids, seed=998, sample_group="A")
    for subset in ([0], pids[::-1], [12, 2**53, -5]):
        batch = emit(subset, seed=998, sample_group="A")
        original.batch(subset).require_same_births(batch)
    independent = emit(pids, seed=998, sample_group="B")
    assert not np.array_equal(independent.position_m, original.position_m)


def test_electron_source_step_cold_read(tmp_path):
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import cold_read, export_step
    from msdesign.geometry.electrodes import ElectrodeSet

    gun = example_gun().design.assembly.layout("gun").electrode_geometry
    from msdesign.adapters.comsol.geometry import projection
    features, box = projection(gun)
    assert features["b0.shape"] == "Helix" and features["b1.shape"] == "Revolve"
    assert box is None
    gun_path = export_step(gun, tmp_path / "gun", mode="package")
    tube = example_tube()
    ei = ElectrodeSet.local("ei", tube.design.electrodes)
    tube_path = export_step(ei, tmp_path / "ei", mode="parts")
    index = json.loads((tube_path / "geometry.json").read_text())
    assert index["scope"] == "solid_electrodes_only"
    assert {row["body"] for row in index["members"]} == {"cathode", "anode"}
    # A different gas and launch volume must leave every delivered part unchanged.
    other_run = replace(tube, neutral_density_m3=0,
                        source=replace(tube.source, release_radius_m=.0005, release_start_m=.003))
    assert len(cold_read(tube_path, ElectrodeSet.local("ei", other_run.design.electrodes))) == 2
    program = """
import sys
from msdesign.adapters.cadquery import cold_read, geometry_relations
from msdesign.assemblies.designs.wehnelt_gun.design import example_gun, transverse
from dataclasses import replace
from msdesign.components.ionization_cell import AperturedTube
from msdesign.geometry.electrodes import ElectrodeSet
setup = example_gun()
g = setup.design.emitter
gun = cold_read(sys.argv[1], setup.design.assembly.layout("gun").electrode_geometry, atol_m3=1e-15)
parts = cold_read(sys.argv[2], ElectrodeSet.local("ei", AperturedTube().electrodes))
assert len(gun) == 3 and not any(geometry_relations(gun, cross_instance_only=False)[:2])
wire, cup, anode = (gun["emitter" if n == "filament" else "optics", n] for n in ("filament", "wehnelt", "anode"))
assert 0.62 < wire.distance(cup) < 0.63
assert abs(cup.distance(anode) - 12) < 1e-6
for turn in range(5):
    for f in (.25, .75):
        assert wire.isInside(tuple(1000*transverse(g).position(g.path.position_m(turn+f))))
        assert not wire.isInside(tuple(1000*transverse(g).position(replace(g, handedness=-1).path.position_m(turn+f))))
for part, radius, z in ((cup, 1., 1.75), (anode, 1.5, 14.5)):
    assert not part.isInside((radius-.001, 0., z)) and part.isInside((radius+.001, 0., z))
assert set(parts) == {("ei", "cathode"), ("ei", "anode")}
a, b = parts["ei", "cathode"], parts["ei", "anode"]
assert abs(a.distance(b) - 100.) < 1e-8
for part, z in ((a, -.5), (b, 100.5)):
    assert not part.isInside((1.999, 0., z)) and part.isInside((2.001, 0., z))
"""
    other = tmp_path / "cold"
    other.mkdir()
    subprocess.run([sys.executable, "-I", "-c", program, str(gun_path), str(tube_path)],
                   cwd=other, check=True)

    cathode, anode = tube.design.electrodes
    blocked = replace(cathode, body=replace(cathode.body, shape=cathode.body.shape.base))
    bad = export_step(ElectrodeSet.local("ei", (blocked, anode)), tmp_path / "blocked.step")
    with pytest.raises(ValueError, match="STEP"):
        cold_read(bad, ei)


def test_cold_ionization_conservation_direct_links_and_replay(tmp_path):
    from msdesign.particles.provenance import Production, validate_production
    from msdesign.physics import ion
    from msdesign.store.codecs.births import read_births, read_production, write_births, write_production

    ev, tube, pid = ELEMENTARY_CHARGE_C, example_tube(), 2**53+1
    source = tube.source.release([pid, 9], seed=2, sample_group="run", cohort="primary")
    source = replace(source, weight=[4., 1.])
    event = PrimaryLoss(pid, 1e-7, (0,0,.03), 40*ev, 25*ev, True, event_id=pid)
    later = replace(event, event_id=6, time_s=2e-7, position_m=(0,0,.06),
                    energy_before_j=25*ev, energy_after_j=10*ev)
    model = dict(scope="gas", ion_species=ion(28,1), threshold_j=13*ev,
                 incoming_direction=[0,0,1], outgoing_direction=[0,0,1], electron_cm_direction=[1,0,0])
    ions, electrons, links = tube.cold_products(source, [event, later], **model)
    assert links[0].parents == (("primary", pid),) and links[0].products[0] == ("gas/ion", pid)
    assert ions.weight.tolist() == electrons.weight.tolist() == [4.,4.]
    mi, me = ions.species.mass_kg, electrons.species.mass_kg
    vi, ve = ions.velocity_m_s, electrons.velocity_m_s
    kinetic = .5*(mi*np.sum(vi**2, axis=1)+me*np.sum(ve**2, axis=1))
    np.testing.assert_allclose(kinetic/ev, 2., rtol=1e-13)
    momentum = mi*vi + me*ve
    np.testing.assert_allclose(momentum[:, :2], 0., atol=1e-38)
    np.testing.assert_allclose(momentum[:,2], np.sqrt(2*me*ev)*(np.sqrt([40,25])-np.sqrt([25,10])))
    with pytest.raises(ValueError, match="(?i)recoil"):
        tube.cold_products(source, [event], **dict(model, threshold_j=15*ev))
    child = replace(ions.batch([6]), cohort="fragment", time_s=[3e-7])
    fragment = Production(("dissociation", 6), "example-v1", 3e-7, (0,0,.06),
                          (("gas/ion", 6),), (("fragment", 6),))
    groups = source, ions, electrons, child
    records = (fragment, *links)
    from msdesign.particles.provenance import require_yield
    args = dict(model=links[0].model, event_counts={("primary",pid):2, ("primary",9):0},
                product_species=(ions.species,electrons.species), capacity=4)
    assert require_yield(groups, records, **args) == 4
    from msdesign.assemblies.models.ion_extraction import ion_yield
    counts = args["event_counts"] | {("gas/electron", pid): 0, ("gas/electron", 6): 0}
    conditions = dict(model=args["model"], ion=ions.species, event_counts=counts, capacity=4,
                      extracted=[("gas/ion", pid)], accepted=[("gas/ion", pid)])
    report = ion_yield(source, (ions, electrons), links, **conditions)
    assert report.contributions().tolist() == [1, 0]
    np.testing.assert_array_equal(report.positions_m[report.accepted_mask], [[0., 0., .03]])
    assert not report.extracted_mask.flags.writeable
    assert report.accepted.event_yield == .8 and report.formed.event_yield == 1.6
    extraction = ion_yield(source, (ions, electrons), links, **dict(conditions, accepted=None))
    assert extraction.accepted is extraction.accepted_mask is None
    assert extraction.contributions(stage="extracted").tolist() == [1, 0]
    with pytest.raises(ValueError, match="not observed"):
        extraction.contributions()
    empty = ion_yield(source, (ions, electrons), links, **dict(conditions, accepted=()))
    assert empty.accepted.event_yield == 0 and empty.contributions().tolist() == [0, 0]
    from msdesign.tracing.motion import MotionOrigin
    from msdesign.visualization.selection import events
    points = events(MotionOrigin(source, "trial"), event=("gas", "ionization"),
                    particle_ids=source.particle_id[report.parent_rows], position_m=report.positions_m,
                    time_s=ions.time_s, ordinals=[event.event_id, later.event_id]).points([1, 0])
    assert [points.pick(i).sample for i in range(2)] == [6, pid]
    assert points.pick(0).particle_id == points.pick(1).particle_id == pid
    with pytest.raises(ValueError, match="nested"):
        ion_yield(source, (ions, electrons), links, **dict(conditions, accepted=[("gas/ion", 6)]))
    with pytest.raises(ValueError, match="(?i)Insufficient product capacity"):
        require_yield(groups, records, **dict(args, capacity=3))
    with pytest.raises(ValueError, match="(?i)per-parent"):
        require_yield(groups, records, **dict(args, event_counts={("primary",pid):1,("primary",9):1}))
    with pytest.raises(ValueError, match="(?i)species"):
        require_yield(groups, records, **dict(args, product_species=(ions.species,)*2))
    for only_child in (ions, electrons):
        with pytest.raises(ValueError, match="(?i)unknown production population"):
            validate_production((source, only_child), links)
    for wrong in (links, (*records, fragment), (*records, replace(fragment, event=("other",6))),
                  (replace(fragment, parents=(("missing", 6),)), *links)):
        with pytest.raises(ValueError):
            validate_production(groups, wrong)
    a = replace(fragment, time_s=2e-7)
    b = replace(links[1], parents=(("fragment", 6),))
    with pytest.raises(ValueError, match="cycle"):
        validate_production((*groups[:3], replace(child, time_s=[2e-7])), [links[0], b, a])
    file = tmp_path/"ions.parquet"
    write_births(file, ions, frame="tube", basis="stationary target example")
    restored, _, _ = read_births(file)
    restored.require_same_births(ions)
    with pytest.raises(FileExistsError):
        write_births(file, ions, frame="tube", basis="example")
    table = tmp_path/"events.parquet"
    write_production(table, groups, records)
    assert read_production(table, [child, restored, electrons, source]) == records
    with pytest.raises(ValueError, match="(?i)version"):
        read_production(table, [source, ions, electrons.shifted(time_s=.01), child])


def test_joined_gun_and_tube_do_not_create_a_second_population():
    from msdesign.assemblies.assembly import Assembly, Mount
    from msdesign.geometry.placement import Placement, align
    from msdesign.physics import Species
    from msdesign.physics.gas import Gas

    gun = example_gun().design.assembly
    tube = replace(example_tube(), source=None)
    pose = align(tube.design.frames["entrance"], gun.frame("optics", "anode_exit"), gap_m=.004)
    parent = Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)), (.01, .02, .03))
    device = Assembly((Mount("gun", gun, parent), Mount("ei", tube.design, parent.compose(pose))))
    assert len(device.layout("source").electrode_geometry.members) == 5
    local = thermal_emission(gun.instances["emitter"][0], [9], temperature_k=2300., seed=91, sample_group="join", time_s=1e-6).physical
    source = device.births("gun/emitter", local)
    np.testing.assert_array_equal(source.time_s, local.time_s)
    np.testing.assert_allclose(source.velocity_m_s, device.instances["gun/emitter"][1].vector(local.velocity_m_s))
    with pytest.raises(ValueError, match="crossing"):
        device.births("gun/emitter", replace(local, state_kind="crossing"))
    _, installed = device.instances["ei"]
    gas = Gas(Species("N2", 4.65e-26, 0.), tube.neutral_density_m3, 300.)
    field = tube.design.gas_field(gas, placement=installed, instance="ei")
    point = installed.position((0, 0, .001))
    assert field.sample(point, 1e-6).gases == (gas,)
    event = PrimaryLoss(9, 2e-6, point, 40*ELEMENTARY_CHARGE_C, 25*ELEMENTARY_CHARGE_C, True)
    assert tube.summarize(source, [event], {9: "unknown"}, placement=installed)["ionizations"] == 1
    with pytest.raises(ValueError, match="bore"):
        tube.summarize(source, [event], {9: "unknown"})
    bias = GunBias(0., -.25, 82.)
    table = device.wiring().bind(bias.channels("gun") | tube.channels("ei"))
    assert table.voltages_v(0)["gun/optics", "anode"] == 82.
    assert table.voltages_v(0)["ei", "anode"] == 70.
    assert tube.summarize(source, [], {9: "unknown"})["population"] == (1, 1.)
    with pytest.raises(ValueError, match="test source"):
        tube.independent_source()
    with pytest.raises(ValueError, match="monitor"):
        replace(tube, source=replace(example_tube().source, release_start_m=.099))


def test_supply_spatial_temperature_and_space_charge_references():
    from scipy.constants import epsilon_0, k
    from scipy.integrate import solve_ivp
    from scipy.special import erfcx
    from msdesign.components.electron_emitter import PlanarCathode, StraightFilament
    from msdesign.physics.emission import (thermionic_current_density, langmuir_fry, child_langmuir,
                                          planar_transmission, sampled_barrier)

    e = ELEMENTARY_CHARGE_C
    j = thermionic_current_density(2500, 4.5*e, 1.1e6)
    assert j == pytest.approx(5830.04583)
    assert child_langmuir(.001, 100.) == pytest.approx(2333.95194)
    assert langmuir_fry(.001, 100, 2500, j/1e4).minimum_m == 0.
    solution = langmuir_fry(.001, 100, 2500, j)
    # A common barrier responds to the total current, even when births arrive in two batches.
    with pytest.raises(ValueError):
        langmuir_fry(.001, 100, 2500, [j/2, j/2])
    assert solution.transmitted_a_m2 < 2*langmuir_fry(.001, 100, 2500, j/2).transmitted_a_m2
    vt = k*2500/e
    assert planar_transmission(2500, 0.) == 1.
    assert planar_transmission(2500, -vt*np.log(2.)) == pytest.approx(.5)
    with pytest.raises(ValueError, match="nonpositive"):
        planar_transmission(2500, vt)
    y = np.array([0., 7., 13., 21.])
    assert sampled_barrier(y*1e-6, -70.+.002*(y-11.)**2) == pytest.approx((11e-6, -.242))
    field = -.004*(y-11.)*1e6
    assert sampled_barrier(y*1e-6, normal_field_v_m=field) == pytest.approx((11e-6, -.242))
    with pytest.raises(ValueError, match="Choose"):
        sampled_barrier(y, y, normal_field_v_m=field)
    with pytest.raises(ValueError, match="transition"):
        sampled_barrier(y, normal_field_v_m=[1., -1., 1., -1.])
    for v in ([0., 1., 2., 3.], [1., 0., 0., 1.], [1., 0., 2., 1.]):
        with pytest.raises(ValueError, match="interior"):
            sampled_barrier(y, v)
    assert solution.transmitted_a_m2 == pytest.approx(j*np.exp(solution.minimum_v/vt))
    # Independent integration of the second-order Poisson equation from both sides of the barrier.
    for sign, x, voltage in [(-1., 0., 0.), (1., .001, 100.)]:
        def rhs(_, state):
            u = np.sqrt(max(0., (state[0]-solution.minimum_v)/vt))
            return state[1], solution.transmitted_a_m2/epsilon_0*np.sqrt(np.pi*electron().mass_kg/(2*k*2500))*erfcx(sign*u)
        result = solve_ivp(rhs, (solution.minimum_m, x), [solution.minimum_v, 0.], atol=1e-11, rtol=1e-10)
        assert result.success and result.y[0, -1] == pytest.approx(voltage, abs=1e-6)
    disk = PlanarCathode(.002, .001, "W")
    from msdesign.geometry.placement import Placement
    optics = example_gun().design.optics
    coaxial = replace(disk, radius_m=.0012, thickness_m=.0002)
    wehnelt_gun(coaxial, optics, placement=Placement(), clearance_m=.00029)
    with pytest.raises(ValueError, match="clearance"):
        wehnelt_gun(coaxial, optics, placement=Placement(translation_m=(.00031, 0., 0.)))
    wire = StraightFilament(50e-6, .001, "W")
    kw = dict(particle_ids=range(300), seed=12, sample_group="temp")
    model = dict(work_function_j=4.5*e, richardson_a_m2_k2=1.1e6)
    for cathode in (disk, wire, HelicalFilament()):
        sample = thermal_emission(cathode, temperature_k=2500, **kw, **model)
        assert sample.physical.weight.sum()*e == pytest.approx(j*cathode.area_m2)
        assert np.all(np.sum(sample.physical.velocity_m_s*sample.normals, axis=1) > 0)
        assert sample.physical.weight_kind == "rate"
        with pytest.raises(ValueError, match="one intensity"):
            thermal_emission(cathode, temperature_k=2500, calibrated_a=1., **model, **kw)
        measured = thermal_emission(cathode, temperature_k=2500, calibrated_a=.2, **kw)
        assert measured.physical.weight.sum()*e == pytest.approx(.2)
    sample = thermal_emission(wire, temperature_k=lambda p: 2400+1.e5*p[:, 2], **kw, **model)
    assert np.corrcoef(sample.temperature_k, sample.physical.weight)[0, 1] > .98
    assert not sample.physical.position_m.flags.writeable and not sample.normals.flags.writeable


def test_crossed_source_spare_and_shared_anode():
    from msdesign.assemblies.assembly import Mount
    from msdesign.assemblies.designs.electron_ionization_source.design import electron_ionization_source, upstream_gun
    from msdesign.components.collector.collector import PlanarCollector
    from msdesign.components.electron_emitter import StraightFilament
    from msdesign.components.ionization_cell import CrossedCell
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.solids import Cylinder
    from msdesign.physics.gas import Gas
    from msdesign.physics.species import Species

    wire = StraightFilament(50e-6, .001, "W")
    supplies = tuple(Mount(name, wire, Placement(translation_m=(x, 0., -.005)))
                     for name, x in [("a", -.001), ("b", .001)])
    cell = CrossedCell.square(.003, .006, .0005, .001)
    wider = replace(cell, repeller_size_m=(.008, .006), repeller_thickness_m=.0008)
    assert wider.electrodes[0] != cell.electrodes[0] and wider.electrodes[1] == cell.electrodes[1]
    assert wider.frames == cell.frames and wider.planes == cell.planes
    thicker = replace(cell, extractor_radius_m=.004, extractor_thickness_m=.001)
    assert thicker.electrodes[0] == cell.electrodes[0] and thicker.planes[1] == cell.planes[1]
    np.testing.assert_allclose(thicker.planes[0].center_m, (.004, 0., 0.))
    assert replace(cell, length_m=.008, width_m=.004).electrodes == cell.electrodes
    with pytest.raises(ValueError, match="aperture"):
        replace(cell, extractor_radius_m=cell.ion_radius_m)
    from msdesign.geometry.material import clearance_m
    from msdesign.tracing.crossings import sampled_crossings
    from msdesign.tracing.motion import SampledTrack
    from msdesign.tracing.contacts import first_chord_entry
    from msdesign.tracing.terminal import TrackEnd
    extractor = cell.electrodes[1].body
    # A track can leave the domain on the far side after crossing the rim.
    points = np.array([[3.2, .99, 0.], [3.497, 1.0028, 0.],
                       [3.504, .997, 0.], [3.5, 1., 0.], [3.25, 3.01, 0.]])*1e-3
    np.testing.assert_allclose(clearance_m(extractor, points)*1e6, [10., -2.8, 5., 0., 10.], atol=1e-10)
    for radius, through, strike in [(.928, True, False), (1.003, False, True), (3.434, False, False)]:
        path = np.array([[2.99, radius, 0.], [3.51, radius, 0.]])*1e-3
        v = np.tile((path[1]-path[0])/1e-7, (2, 1))
        track = SampledTrack([0., 1e-7], path, v, TrackEnd(63, "duration", complete=True))
        assert bool(list(sampled_crossings(track, cell.planes[0]))) == through
        assert (first_chord_entry(track, extractor, max_gap_s=1e-7) is not None) == strike
    cup = example_gun().design.optics.electrodes[0].body
    along_lip = np.array([[.97, 0., 1.75], [1.065, 0., 1.75], [1., 0., 1.95]])*1e-3
    np.testing.assert_array_equal(cup.contains(along_lip), [False, True, False])
    np.testing.assert_allclose(clearance_m(cup, along_lip)*1e6, [30., -65., 50/np.sqrt(2)])
    plate = PlanarCollector(Cylinder(.002, .0005), grounded=False)
    device = electron_ionization_source(cell, supplies=supplies, collector=plate, collector_gap_m=.001)
    layout = device.layout("ei", planes=True)
    assert len(layout.electrode_geometry.members) == 5 and len(layout.planes) == 3
    assert device.instances["collector"][1].translation_m[2] == .004
    np.testing.assert_allclose(device.frame("collector", "active").rotation, np.diag((1., -1., -1.)), atol=1.e-15)
    longer = device.with_part("cell", replace(cell, length_m=.008))
    assert longer.frame("collector", "active").translation_m[2] == .005
    assert longer.instances["a"] == device.instances["a"]
    assert len(device.wiring().inputs) == 5
    source = thermal_emission(wire, [91], temperature_k=2500, seed=10, sample_group="dual").physical
    assert device.births("a", source).position_m[0, 0] < 0 < device.births("b", source).position_m[0, 0]
    assert len(device.layout("ei").electrode_geometry.members) == 5
    from msdesign.adapters.simion.geometry import native_gem
    from msdesign.adapters.simion.grid import project_grid
    from msdesign.geometry.extent import Extent
    bare = electron_ionization_source(cell).layout("bare").electrode_geometry
    region = Extent((-.005,)*3, (.005,)*3)
    field = native_gem(bare, pitch_m=.00025, origin_m=region.low_m, extent_m=(.01,)*3,
                       surface="fractional", ideal_grids=(), deflection_m=1e-6)
    contact = project_grid(bare, pitch_m=.000125, domain=region, ideal_grids=())
    assert field.problem == contact.problem and field.origin_m == contact.origin_m
    gas = Gas(Species("Ar", 6.63e-26, 0.), 1.e19, 300)
    assert cell.gas_field(gas).sample((0., 0., 0.), 0.).gases == (gas,)
    assert wider.gas_field(gas).regions[0].faces == cell.gas_field(gas).regions[0].faces
    assert not wider.gas_field(gas, size_m=(.005, .002, .006)).regions[0].covers((0., .002, 0.))
    tube = example_tube().design
    ref = example_gun()
    optics = replace(ref.design.optics, anode=None)
    gun = wehnelt_gun(ref.design.emitter, optics, placement=transverse(ref.design.emitter))
    mount = upstream_gun(gun, "optics/cup_exit", gap_m=.012)
    shared = electron_ionization_source(tube, supplies=(mount,))
    assert len(shared.layout("shared").electrode_geometry.members) == 4
    assert shared.frame("gun/optics", "cup_exit").translation_m[2] == pytest.approx(-.013)
    assert ("gun/optics", "anode") not in shared.wiring().inputs
    changed = shared.with_part("cell", replace(tube, entrance_thickness_m=.0015))
    assert changed.frame("gun/optics", "cup_exit").translation_m[2] == pytest.approx(-.0135)
    assert changed.extract("cell").planes == tube.planes
    outlet = replace(tube, exit_thickness_m=.003, exit_radius_m=.001)
    assert outlet.frames["entrance_face"] == tube.frames["entrance_face"]
    assert outlet.planes[1].radius_m == .001 and outlet.planes[0] == tube.planes[0]
    assert outlet.frames["exit_face"].translation_m[2] == pytest.approx(.103)
    src = replace(example_tube().source, release_radius_m=.003)
    assert replace(example_tube(), design=outlet, source=src).independent_source() == src
    with pytest.raises(ValueError, match="bore"):
        replace(example_tube(), source=replace(src, release_radius_m=tube.bore_radius_m))

    slit = replace(cell, ion_radius_m=None, ion_size_m=(.001, .002), ion_offset_m=(.001, -.0005))
    assert slit.frames["extraction"].translation_m == pytest.approx((.0035, .001, -.0005))
    assert slit.planes[0].half_widths_m == (.0005, .001)
    assert not slit.electrodes[1].body.contains((.0032, .001, -.0005))
    assert slit.electrodes[1].body.contains((.0032, 0., 0.))
    with pytest.raises(ValueError, match="aperture"):
        replace(slit, ion_offset_m=(.0025, 0.))


def test_ei_reopened_gun_tracks_cell_and_anode_without_freezing_emitter():
    from msdesign.assemblies.designs.electron_ionization_source.design import electron_ionization_source, upstream_gun
    from msdesign.components.ionization_cell import CrossedCell
    from msdesign.model_io.model import document, restore

    gun = example_gun().design
    cell = CrossedCell.square(.003, .006, .0005, .001)
    mount = upstream_gun(gun, "optics/anode_exit", gap_m=.001)
    device = electron_ionization_source(cell, supplies=(mount,))
    again = restore(document(device))
    changed = replace(gun, emitter=replace(gun.emitter, pitch_m=.00025),
                      optics=replace(gun.optics, anode=replace(gun.optics.anode, gap_m=.013)))
    edited = again.with_part("cell", replace(cell, length_m=.008)).with_part("gun", changed)
    assert device.frame("gun/optics", "anode_exit").translation_m[2] == pytest.approx(-.004)
    assert edited.frame("gun/optics", "anode_exit").translation_m[2] == pytest.approx(-.005)
    assert edited.instances["gun/emitter"][1].translation_m[0] == pytest.approx(-.000625)
    assert edited.wiring() == device.wiring()
    fixed = replace(gun.emitter, pitch_m=None, span_m=.001, turns=4)
    assert fixed.path.pitch_m == .00025 and transverse(fixed).translation_m[0] == -.0005
    assert fixed.body == replace(gun.emitter, pitch_m=.00025, turns=4).body
    with pytest.raises(ValueError, match="pitch"):
        replace(fixed, pitch_m=.0003)


def test_partial_rates_competing_first_events_and_rare_weights():
    from msdesign.physics.collisions.ionization import nitrogen_parent_ion, argon_effective_ionization
    from msdesign.physics.gas import Gas
    from msdesign.analysis.beam.first_event import Exposure
    e = ELEMENTARY_CHARGE_C
    for factory in (nitrogen_parent_ion, argon_effective_ionization):
        channel = factory(primary_fraction=.5)
        assert channel.area(1e6) == 0
        speed = np.sqrt(140*e/electron().mass_kg)
        ref = 1.78 if factory is nitrogen_parent_ion else 970*54.2/140**2 + .06*54.2**2*np.exp(-70/9)
        assert channel.area(speed)/1e-20 == pytest.approx(ref)
        with pytest.raises(ValueError, match="extrapolation"):
            channel.area(1e7)
        gas = Gas(channel.target, 1e19, 0)
        path = Exposure.from_path([0., .1/speed], [[0., 0., speed]], gas=gas, channels=[channel])
        assert path.probabilities.sum() == pytest.approx(-np.expm1(-.01*ref))
    data = Exposure([0., 1., 2., 4.], [[0., 0.], [.2, .4], [.3, .6]])
    assert data.probabilities[:, 0].sum() == pytest.approx(-np.expm1(-2.4)/3)
    t, w = data.conditional(0, [0., .5, .99], parent_weight=12.)
    assert t[0] == 1 and t[-1] < 4 and np.all(np.diff(t) > 0)
    assert w.sum() == pytest.approx(-4*np.expm1(-2.4))
    rare = Exposure([0., 1.], [[1e-19]])
    t, w = rare.conditional(0, [.25, .75], parent_weight=1e19)
    np.testing.assert_allclose(t, [.25, .75])
    assert w.sum() == pytest.approx(1.)
    with pytest.raises(ValueError, match="No first-event"):
        Exposure([0., 1.], [[0.]]).conditional(0, [.1], parent_weight=1.)


def test_exposure_retains_survival_across_vacuum_and_rejects_gaps():
    from msdesign.analysis.beam.first_event import Exposure
    from msdesign.physics.collisions.ionization import nitrogen_parent_ion
    from msdesign.physics.gas import Gas
    from msdesign.tracing.motion import SampledTrack
    from msdesign.tracing.terminal import TrackEnd

    channel = nitrogen_parent_ion(primary_fraction=.5)
    speed = np.sqrt(140*ELEMENTARY_CHARGE_C/electron().mass_kg)
    t = np.arange(6)*1e-9
    velocity = np.tile([0., 0., speed], (len(t), 1))
    track = SampledTrack(t, velocity*t[:, None], velocity, TrackEnd(7, "duration", complete=True))
    gas = Gas(channel.target, 1e21, 0.)
    kw = dict(gas=gas, channels=[channel], windows_s=[[.5e-9, 1.5e-9], [3e-9, 4e-9]])
    data = Exposure.from_track(track, max_gap_s=1.1e-9, **kw)
    depth = 1e-9*speed*gas.density_m3*channel.area(speed)
    expected = -np.expm1(-2*depth)
    assert data.probabilities.sum() == pytest.approx(expected)
    times, w = data.conditional(0, [0., .99, np.nextafter(1., 0.)], parent_weight=3.)
    assert times[0] == .5e-9 and 3e-9 < times[1] < times[2] < 4e-9
    assert w.sum() == pytest.approx(3*expected)
    with pytest.raises(ValueError, match="gap"):
        Exposure.from_track(track, max_gap_s=.5e-9, **kw)
    with pytest.raises(ValueError, match="visits"):
        Exposure.from_track(track, max_gap_s=2e-9, **dict(kw, windows_s=[[0., 3e-9], [2e-9, 5e-9]]))


def test_conditional_samples_use_the_original_population_even_after_reordering():
    from msdesign.analysis.beam.first_event import conditional_contributions
    from msdesign.particles.release import ParticleRelease

    q = np.zeros((3, 3))
    source = ParticleRelease(electron(), [17, 2, 9], [1., 2., 3.], [1., 1., 0.], q, q)
    samples = ParticleRelease(electron(), [8, 4, 6], [.2, .5, .3], [1., 2., 3.], q, q,
                              state_kind="secondary", weight_kind="importance", weight_basis="first event")
    args = dict(parent_by_id={4: 2, 6: 17, 8: 17}, selected_ids=[6, 8])
    assert conditional_contributions(source, samples, **args).tolist() == [.5, 0., 0.]
    with pytest.raises(ValueError, match="parent weight"):
        conditional_contributions(source, replace(samples, weight=[.9, .5, .3]), **args)
    with pytest.raises(ValueError, match="precedes"):
        conditional_contributions(source, replace(samples, time_s=[0., 2., 3.]), **args)
    with pytest.raises(ValueError, match="Incomplete"):
        conditional_contributions(source, samples, parent_by_id={6: 17, 8: 17}, selected_ids=[])


def test_surface_flux_and_confirmed_collection_only():
    from scipy.constants import k
    from msdesign.assemblies.models.electron_optics import destinations
    from msdesign.components.electron_emitter import PlanarCathode
    from msdesign.tracing.terminal import BoundaryEvent, TrackEnd

    pop = thermal_emission(PlanarCathode(.002, .001, "W"), range(4096), temperature_k=2500.,
                           seed=8202, sample_group="disk")
    v = pop.physical.velocity_m_s/np.sqrt(k*2500/electron().mass_kg)
    np.testing.assert_allclose(np.mean(v*v, axis=0), [1., 1., 2.], atol=.1)
    assert np.mean(v[:, 2]/np.linalg.norm(v, axis=1)) == pytest.approx(2/3, abs=.02)
    source = pop.launch(1e-6).batch([0, 1, 2, 3, 4])
    assert np.all(source.position_m[:, 2] == 1e-6) and np.all(pop.physical.position_m[:, 2] == 0.)
    em, plate = ("source", "cathode"), ("collector", "plate")
    ends = [TrackEnd(i, "contact", complete=True, stop_s=1e-9,
                     boundary=BoundaryEvent(1e-9, "electrode", "selection", body))
            for i, body in enumerate((em, plate, plate))]
    ends.extend(TrackEnd(i, "unknown", complete=False) for i in (3, 4))
    kw = dict(emitter=em, collector=plate, active_ids=[1])
    labels = destinations(source, ends, unreleased_ids=[4], **kw)
    assert list(labels.values()) == ["back_bombardment", "collected", "other_wall", "unknown", "unreleased"]
    with pytest.raises(ValueError, match="Non-release"):
        destinations(source, ends, unreleased_ids=[0], **kw)
    with pytest.raises(ValueError, match="contact"):
        destinations(source, ends, **dict(kw, active_ids=[0]))
