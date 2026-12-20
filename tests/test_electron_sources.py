from dataclasses import replace
from functools import partial
import json
import subprocess
import sys

import numpy as np
import pytest

from msdesign.components.apertured_tube_electron_impact_ion_source import (
    IonizationEvent, PrimaryStudy, example_tube,
)
from msdesign.components.transverse_helical_filament_wehnelt_electron_gun import (
    GunBias, GunGeometry, GunSetup, example_gun, thermal_emission, utilization,
)
from msdesign.physics import ELEMENTARY_CHARGE_C, electron
from msdesign.store.codecs.parameters import read_parameters, write_parameters


def test_cold_reopen_stages_and_tube(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    gun = replace(example_gun(), temperature_k=2400., bias=GunBias(0., -.5, 83.))
    for stage in ("geometry", "electrostatics", "emission"):
        write_parameters(models / f"{stage}.json", gun.snapshot(stage))
    tube = example_tube()
    write_parameters(models / "tube.json", tube.snapshot())
    cold_dir = tmp_path / "independent"
    cold_dir.mkdir()
    program = """
import sys
from pathlib import Path
from msdesign.components.apertured_tube_electron_impact_ion_source import PrimaryStudy
from msdesign.components.transverse_helical_filament_wehnelt_electron_gun import GunSetup
from msdesign.store.codecs.parameters import read_parameters
models = Path(sys.argv[1])
for stage in ('geometry', 'electrostatics', 'emission'):
    name, model = GunSetup.from_snapshot(read_parameters(models / (stage + '.json')))
    assert name == stage and model.geometry.turns == 5
    assert model.geometry.anode_gap_m == 0.012
    assert (None if model.bias is None else model.bias.anode) == (None if stage == 'geometry' else 83.)
    assert model.temperature_k == (2400. if stage == 'emission' else None)
tube = PrimaryStudy.from_snapshot(read_parameters(models / 'tube.json'))
assert tube.source.release_radius_m < tube.geometry.aperture_radius_m < tube.geometry.bore_radius_m
"""
    subprocess.run([sys.executable, "-I", "-c", program, str(models)], cwd=cold_dir, check=True)
    _, bare = GunSetup.from_snapshot(read_parameters(models / "geometry.json"))
    _, biased = GunSetup.from_snapshot(read_parameters(models / "electrostatics.json"))
    _, complete = GunSetup.from_snapshot(read_parameters(models / "emission.json"))
    with pytest.raises(ValueError, match="(?i)potential"):
        bare.snapshot("electrostatics")
    with pytest.raises(ValueError, match="(?i)potential"):
        replace(bare, bias={"anode": 83.})
    for incomplete in (bare, biased):
        with pytest.raises(ValueError, match="(?i)temperature"):
            thermal_emission(incomplete.geometry, [5], temperature_k=incomplete.temperature_k, seed=2, sample_group="cold")
    assert replace(biased, temperature_k=2400.) == complete
    file = models / "emission.json"
    data = read_parameters(file)
    assert data["materials"] == {"filament": "tungsten"}
    assert (data["emission"]["body"], data["emission"]["region"]) == ("filament", "lateral")
    data["emission"]["species"]["charge_c"] *= -1
    write_parameters(file, data)
    with pytest.raises(ValueError, match="contradicts"):
        GunSetup.from_snapshot(read_parameters(file))
    altered = tube.snapshot()
    altered["process"]["secondary_electron"] = True
    with pytest.raises(ValueError, match="contradict"):
        PrimaryStudy.from_snapshot(altered)


def test_measured_sweep_bounds_in_native_domains():
    from msdesign.adapters.comsol.drive import _inputs
    from msdesign.adapters.comsol.geometry import projection
    from msdesign.fields.drive import StaticDrive
    from msdesign.fields.wiring import DriveTable
    from msdesign.geometry.electrodes import ElectrodeSet, members

    gun = example_gun()
    geo = ElectrodeSet.local("beam", gun.geometry.electrodes)
    keys = [("beam", e.group) for _, e in members(geo)]
    drive = DriveTable({key: StaticDrive(0.) for key in keys})
    box = np.array([[-.55,-.35,.55],[.55,.35,1.25]]) * 1e-3
    shape, _ = projection(geo, measurements={keys[0]: (box, 7.443774456667404e-11)})
    src = thermal_emission(gun.geometry, [7], temperature_k=gun.temperature_k, seed=524, sample_group="mesh")
    lo = np.array([-.009, -.009, -.001])
    args = (geo, drive, src, (lo, [.009,.009,.017]), 4, [[0,0,.005]], [0,1e-9], 1e-10)
    assert _inputs(*args, shape=shape)["wall0"] == "beam/filament"
    with pytest.raises(ValueError, match="(?i)domain"):
        _inputs(*args, shape=dict(shape, **{"b0.bounds": "-.01 .01 -.01 .01 0 .002"}))


def test_wire_pitch_and_installed_pa_bounds(tmp_path):
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import export_stl
    from msdesign.adapters.simion import preparation_key
    from msdesign.adapters.simion.geometry import stl_gem
    from msdesign.geometry.electrodes import ElectrodeSet
    from msdesign.store.assets import fingerprint

    gun = example_gun()
    gun = replace(gun, geometry=replace(gun.geometry, wehnelt_radius_m=.0018, anode_radius_m=.0018,
                                        anode_gap_m=.0009))
    geo = ElectrodeSet.local("beam", gun.geometry.electrodes)
    precision = dict(deflection_m=1e-6, angle_rad=.12)
    folder = export_stl(geo, tmp_path/"gun", **precision)
    lo = np.array([-.009, -.009, -.001])
    options = dict(identify=fingerprint, origin_m=lo, extent_m=(.018,)*3, surface="fractional",
                   ideal_grids=(), **precision)
    coarse = stl_gem(geo, folder, pitch_m=2*gun.geometry.wire_radius_m, **options)
    with pytest.raises(ValueError, match="sweep diameter"):
        preparation_key(None, coarse, {}, 1e-7, identify=fingerprint)
    fine = stl_gem(geo, folder, pitch_m=25e-6, **options)
    rows = json.loads((folder/"geometry.json").read_text())["members"]
    # The mesher caches a larger box. It must not change the measured solid.
    np.testing.assert_allclose(rows[1]["bounds_m"], gun.geometry.electrodes[1].body.bounds_m, atol=1e-9, rtol=0)
    owners = json.loads(fine.gem.split("; msdesign owners ")[1])
    assert owners[0][4:] == (np.array(rows[0]["bounds_m"])-lo).tolist()
    assert fine.gem.startswith("pa_define")


def test_gun_release_and_ei_probability_and_counting():
    gun = example_gun()
    assert replace(gun.geometry, turns=np.int32(5)) == gun.geometry
    for turns in (True, 5.):
        with pytest.raises(ValueError):
            replace(gun.geometry, turns=turns)
    with pytest.raises(ValueError):
        replace(gun, temperature_k=True)
    release = thermal_emission(gun.geometry, range(50000), temperature_k=gun.temperature_k, seed=998, sample_group="thermal", time_s=3e-7)
    assert release.species == electron()
    assert np.all(release.time_s == 3e-7)
    energy_j = 0.5 * electron().mass_kg * np.sum(release.velocity_m_s ** 2, axis=1)
    assert energy_j.mean() == pytest.approx(2 * 1.380649e-23 * gun.temperature_k, rel=0.02)
    # Reconstruct the nearest point of the helix from positions alone.
    g = gun.geometry
    x, y, z = release.position_m.T
    z = z - g.center_z_m
    slope = g.pitch_m/(2*np.pi)
    theta = np.arctan2(z, y)
    theta += 2*np.pi*np.rint((x/slope-theta)/(2*np.pi))
    for _ in range(4):
        residual = slope*(x-slope*theta)+g.coil_radius_m*(z*np.cos(theta)-y*np.sin(theta))
        theta += residual/(slope**2+g.coil_radius_m*(y*np.cos(theta)+z*np.sin(theta)))
    axis = g.filament_center_m(theta/(2*np.pi)+g.turns/2)
    normal = (release.position_m-axis)/g.wire_radius_m
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-10)
    v = release.velocity_m_s/np.sqrt(1.380649e-23*gun.temperature_k/electron().mass_kg)
    vn = np.sum(normal*v, axis=1)
    assert np.all(vn > 0) and np.mean(vn**2) == pytest.approx(2., rel=.02)
    assert np.mean(vn < 1.) == pytest.approx(1.-np.exp(-.5), abs=.009)
    assert np.mean(np.sum(v**2, axis=1)-vn**2) == pytest.approx(2., rel=.02)
    sample = thermal_emission(gun.geometry, range(3), temperature_k=gun.temperature_k, seed=998, sample_group="thermal")
    lifted = thermal_emission(gun.geometry, range(3), temperature_k=gun.temperature_k, seed=998, sample_group="thermal", offset_m=2e-6)
    np.testing.assert_allclose(lifted.position_m-sample.position_m, 2e-6*normal[:3], atol=1e-16)
    np.testing.assert_array_equal(lifted.velocity_m_s, sample.velocity_m_s)
    for offset in (-1e-6, g.pitch_m/2-g.wire_radius_m):
        with pytest.raises(ValueError):
            thermal_emission(gun.geometry, [0], temperature_k=gun.temperature_k, seed=998, sample_group="thermal", offset_m=offset)
    close = replace(gun, geometry=replace(g, center_z_m=.001149))
    with pytest.raises(ValueError, match="(?i)cup"):
        thermal_emission(close.geometry, [0], temperature_k=close.temperature_k, seed=998, sample_group="thermal", offset_m=2e-6)
    sample = replace(sample, weight=np.array([2., 4., 1.]))
    collected = utilization(sample, {0: "collected", 1: "timeout", 2: "collected"},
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
    assert utilization(sample, {0: "lost", 1: "timeout", 2: "lost"}, {})["usable_fraction"] == 0.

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
    event = IonizationEvent(0, 1e-7, (0, 0, 0.05), 40 * ELEMENTARY_CHARGE_C,
                            25 * ELEMENTARY_CHARGE_C, True)
    with pytest.raises(ValueError):
        replace(event, ionized=1)
    second = replace(event, time_s=2e-7, energy_before_j=25 * ELEMENTARY_CHARGE_C,
                     energy_after_j=10 * ELEMENTARY_CHARGE_C)
    terminal = {0: "collected", 1: "timeout"}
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
    assert tube.summarize(thermal_emission(gun.geometry, [], temperature_k=gun.temperature_k, seed=0, sample_group="empty"), [], {})["weighted_yield"] is None


@pytest.mark.parametrize("emit", [partial(thermal_emission, GunGeometry(), temperature_k=2700.),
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

    gun = ElectrodeSet.local("gun", GunGeometry().electrodes)
    from msdesign.adapters.comsol.geometry import projection
    features, box = projection(gun)
    assert features["b0.shape"] == "Helix" and features["b1.shape"] == "Revolve"
    assert box is None
    gun_path = export_step(gun, tmp_path / "gun", mode="package")
    tube = example_tube()
    ei = ElectrodeSet.local("ei", tube.geometry.electrodes)
    tube_path = export_step(ei, tmp_path / "ei", mode="parts")
    index = json.loads((tube_path / "geometry.json").read_text())
    assert index["scope"] == "solid_electrodes_only"
    assert {row["body"] for row in index["members"]} == {"cathode", "anode"}
    # A different gas and launch volume must leave every delivered part unchanged.
    other_run = replace(tube, neutral_density_m3=0,
                        source=replace(tube.source, release_radius_m=.0005, release_start_m=.003))
    assert len(cold_read(tube_path, ElectrodeSet.local("ei", other_run.geometry.electrodes))) == 2
    program = """
import sys
from msdesign.adapters.cadquery import cold_read, geometry_relations
from msdesign.components.transverse_helical_filament_wehnelt_electron_gun import GunGeometry
from msdesign.components.apertured_tube_electron_impact_ion_source import AperturedTube
from msdesign.geometry.electrodes import ElectrodeSet
g = GunGeometry()
gun = cold_read(sys.argv[1], ElectrodeSet.local("gun", g.electrodes), atol_m3=1e-15)
parts = cold_read(sys.argv[2], ElectrodeSet.local("ei", AperturedTube().electrodes))
assert len(gun) == 3 and not any(geometry_relations(gun, cross_instance_only=False)[:2])
wire, cup, anode = (gun["gun", n] for n in ("filament", "wehnelt", "anode"))
assert 0.62 < wire.distance(cup) < 0.63
assert abs(cup.distance(anode) - 12) < 1e-6
for turn in range(5):
    for f in (.25, .75):
        assert wire.isInside(tuple(1000*g.filament_center_m(turn+f)))
        assert not wire.isInside(tuple(1000*g.filament_center_m(turn+f, handedness=-1)))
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

    cathode, anode = tube.geometry.electrodes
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
    event = IonizationEvent(pid, 1e-7, (0,0,.03), 40*ev, 25*ev, True, event_id=pid)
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

    gun = GunGeometry()
    tube = replace(example_tube(), source=None)
    pose = align(tube.geometry.frames["entrance"], gun.frames["anode_exit"], gap_m=.004)
    parent = Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)), (.01, .02, .03))
    device = Assembly((Mount("gun", gun, parent), Mount("ei", tube.geometry, parent.compose(pose))))
    assert len(device.layout("source").electrode_geometry.members) == 5
    local = thermal_emission(gun, [9], temperature_k=2300., seed=91, sample_group="join", time_s=1e-6)
    source = device.births("gun", local)
    np.testing.assert_array_equal(source.time_s, local.time_s)
    np.testing.assert_allclose(source.velocity_m_s, parent.vector(local.velocity_m_s))
    with pytest.raises(ValueError, match="crossing"):
        device.births("gun", replace(local, state_kind="crossing"))
    _, installed = device.instances["ei"]
    gas = Gas(Species("N2", 4.65e-26, 0.), tube.neutral_density_m3, 300.)
    field = tube.geometry.gas_field(gas, placement=installed, instance="ei")
    point = installed.position((0, 0, .001))
    assert field.sample(point, 1e-6).gases == (gas,)
    event = IonizationEvent(9, 2e-6, point, 40*ELEMENTARY_CHARGE_C, 25*ELEMENTARY_CHARGE_C, True)
    assert tube.summarize(source, [event], {9: "unknown"}, placement=installed)["ionizations"] == 1
    with pytest.raises(ValueError, match="bore"):
        tube.summarize(source, [event], {9: "unknown"})
    bias = GunBias(0., -.25, 82.)
    table = device.wiring().bind(bias.channels("gun") | tube.channels("ei"))
    assert table.voltages_v(0)["gun", "anode"] == 82.
    assert table.voltages_v(0)["ei", "anode"] == 70.
    assert tube.summarize(source, [], {9: "unknown"})["population"] == (1, 1.)
    with pytest.raises(ValueError, match="test source"):
        tube.snapshot()
    with pytest.raises(ValueError, match="collector"):
        replace(tube, source=replace(example_tube().source, release_start_m=.099))
