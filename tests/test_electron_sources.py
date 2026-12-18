from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from msdesign.components.apertured_tube_electron_impact_ion_source import AperturedTube, IonizationEvent
from msdesign.components.transverse_helical_filament_wehnelt_electron_gun import ElectronGun
from msdesign.physics import ELEMENTARY_CHARGE_C, electron
from msdesign.store.codecs.parameters import read_parameters, write_parameters


def test_cold_reopen_stages_and_tube(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    gun = ElectronGun(temperature_k=2400., anode_v=83.)
    for stage in ("geometry", "electrostatics", "emission"):
        write_parameters(models / f"{stage}.json", gun.snapshot(stage))
    tube = AperturedTube()
    write_parameters(models / "tube.json", tube.snapshot())
    cold_dir = tmp_path / "independent"
    cold_dir.mkdir()
    program = """
import sys
from pathlib import Path
from msdesign.components.apertured_tube_electron_impact_ion_source import AperturedTube
from msdesign.components.transverse_helical_filament_wehnelt_electron_gun import ElectronGun
from msdesign.store.codecs.parameters import read_parameters
models = Path(sys.argv[1])
for stage in ('geometry', 'electrostatics', 'emission'):
    name, model = ElectronGun.from_snapshot(read_parameters(models / (stage + '.json')))
    assert name == stage and model.geometry.turns == 5
    assert model.geometry.anode_gap_m == 0.012
    assert model.anode_v == (None if stage == 'geometry' else 83.)
    assert model.temperature_k == (2400. if stage == 'emission' else None)
tube = AperturedTube.from_snapshot(read_parameters(models / 'tube.json'))
assert tube.release_radius_m < tube.aperture_radius_m < tube.bore_radius_m
"""
    subprocess.run([sys.executable, "-I", "-c", program, str(models)], cwd=cold_dir, check=True)
    _, bare = ElectronGun.from_snapshot(read_parameters(models / "geometry.json"))
    _, biased = ElectronGun.from_snapshot(read_parameters(models / "electrostatics.json"))
    _, complete = ElectronGun.from_snapshot(read_parameters(models / "emission.json"))
    with pytest.raises(ValueError, match="电势"):
        bare.snapshot("electrostatics")
    with pytest.raises(ValueError, match="电势"):
        replace(bare, anode_v=83.)
    for incomplete in (bare, biased):
        with pytest.raises(ValueError, match="温度"):
            incomplete.release([5], seed=2, sample_group="cold")
    assert replace(biased, temperature_k=2400.) == complete
    file = models / "emission.json"
    data = read_parameters(file)
    assert data["materials"] == {"filament": "tungsten"}
    assert (data["emission"]["body"], data["emission"]["region"]) == ("filament", "lateral")
    data["emission"]["species"]["charge_c"] *= -1
    write_parameters(file, data)
    with pytest.raises(ValueError, match="contradicts"):
        ElectronGun.from_snapshot(read_parameters(file))
    altered = tube.snapshot()
    altered["process"]["secondary_electron"] = True
    with pytest.raises(ValueError, match="contradict"):
        AperturedTube.from_snapshot(altered)


def test_gun_release_and_ei_probability_and_counting():
    gun = ElectronGun()
    assert replace(gun.geometry, turns=np.int32(5)) == gun.geometry
    for turns in (True, 5.):
        with pytest.raises(ValueError):
            replace(gun.geometry, turns=turns)
    with pytest.raises(ValueError):
        replace(gun, temperature_k=True)
    release = gun.release(range(50000), seed=998, sample_group="thermal", time_s=3e-7)
    assert release.species == electron()
    assert np.all(release.time_s == 3e-7)
    energy_j = 0.5 * electron().mass_kg * np.sum(release.velocity_m_s ** 2, axis=1)
    assert energy_j.mean() == pytest.approx(2 * 1.380649e-23 * gun.temperature_k, rel=0.02)
    sample = gun.release(range(3), seed=998, sample_group="thermal")
    sample = replace(sample, weight=np.array([2., 4., 1.]))
    collected = gun.utilization(sample, {0: "collected", 1: "timeout", 2: "collected"},
                                {0: 70 * ELEMENTARY_CHARGE_C, 2: 80 * ELEMENTARY_CHARGE_C})
    assert collected["collection_fraction"] == pytest.approx(3 / 7)
    assert collected["population"] == (3, 7.)
    assert collected["usable_fraction"] == pytest.approx(2 / 7)
    assert gun.utilization(sample, collected["terminal"],
                           {0: 70 * ELEMENTARY_CHARGE_C, 2: 80 * ELEMENTARY_CHARGE_C},
                           usable_energy_window_j=(75 * ELEMENTARY_CHARGE_C, 85 * ELEMENTARY_CHARGE_C)
                           )["usable_fraction"] == pytest.approx(1 / 7)
    with pytest.raises(ValueError, match="母群"):
        gun.utilization(sample, {0: "collected"}, {0: 70 * ELEMENTARY_CHARGE_C})
    with pytest.raises(ValueError):
        gun.utilization(sample, collected["terminal"], {0: True, 2: 0.})
    assert gun.utilization(sample, {0: "lost", 1: "timeout", 2: "lost"}, {})["usable_fraction"] == 0.

    tube = AperturedTube()
    assert replace(tube, release_speed_m_s=np.float32(10000)).initial_energy_j == tube.initial_energy_j
    assert tube.initial_energy_j / ELEMENTARY_CHARGE_C == pytest.approx(0.0002842815)
    assert tube.first_event_probability() == pytest.approx(0.01980132669)
    assert tube.first_event_probability(0.2) == pytest.approx(0.03921056085)
    assert replace(tube, neutral_density_m3=2e19).first_event_probability() == pytest.approx(0.03921056085)
    assert replace(tube, neutral_density_m3=0).first_event_probability() == 0

    incoming = tube.release(range(2), seed=997, sample_group="primary")
    assert np.all(np.hypot(*incoming.position_m[:, :2].T) < tube.release_radius_m)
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
    with pytest.raises(ValueError, match="母群"):
        tube.summarize(incoming, [], {})
    assert tube.summarize(gun.release([], seed=0, sample_group="empty"), [], {})["weighted_yield"] is None


@pytest.mark.parametrize("model", [ElectronGun(), AperturedTube()])
def test_source_draws_are_independent_of_splitting_and_order(model):
    with pytest.raises(ValueError, match="样本组"):
        model.release([], seed=998, sample_group="")
    pids = [2**53 + 1, 0, -5, 2**53, 12]
    original = model.release(pids, seed=998, sample_group="A")
    for subset in ([0], pids[::-1], [12, 2**53, -5]):
        batch = model.release(subset, seed=998, sample_group="A")
        original.batch(subset).require_same_births(batch)
    independent = model.release(pids, seed=998, sample_group="B")
    assert not np.array_equal(independent.position_m, original.position_m)


def test_electron_source_step_cold_read(tmp_path):
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import cold_read, export_step
    from msdesign.geometry.electrodes import ElectrodeSet

    gun = ElectrodeSet.local("gun", ElectronGun().electrodes)
    from msdesign.adapters.comsol.geometry import projection
    features, box = projection(gun)
    assert features["b0.shape"] == "Helix" and features["b1.shape"] == "Revolve"
    assert box is None
    gun_path = export_step(gun, tmp_path / "gun", mode="package")
    tube = AperturedTube()
    ei = ElectrodeSet.local("ei", tube.electrodes)
    tube_path = export_step(ei, tmp_path / "ei", mode="parts")
    index = json.loads((tube_path / "geometry.json").read_text())
    assert index["scope"] == "solid_electrodes_only"
    assert {row["body"] for row in index["members"]} == {"cathode", "anode"}
    # A different gas and launch volume must leave every delivered part unchanged.
    other_run = replace(tube, neutral_density_m3=0, release_radius_m=.0005, release_start_m=.003)
    assert len(cold_read(tube_path, ElectrodeSet.local("ei", other_run.electrodes))) == 2
    program = """
import sys
from msdesign.adapters.cadquery import cold_read, geometry_relations
from msdesign.components.transverse_helical_filament_wehnelt_electron_gun import ElectronGun
from msdesign.components.apertured_tube_electron_impact_ion_source import AperturedTube
from msdesign.geometry.electrodes import ElectrodeSet
g = ElectronGun().geometry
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

    cathode, anode = tube.electrodes
    blocked = replace(cathode, body=replace(cathode.body, shape=cathode.body.shape.base))
    bad = export_step(ElectrodeSet.local("ei", (blocked, anode)), tmp_path / "blocked.step")
    with pytest.raises(ValueError, match="STEP"):
        cold_read(bad, ei)
