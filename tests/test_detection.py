"""Detection at recorded events, calibrated response, assembly delivery and native settings."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from msdesign.analysis.detection.incidents import Incidents, Interactions
from msdesign.analysis.detection.response import collection, independent_counts, linear_response, mixture_response, sample_outputs
from msdesign.assemblies.assembly import Assembly, Mount, geometry_only
from msdesign.components.collector.collector import FaradayCup, PlanarCollector
from msdesign.components.microchannel_plate.plate import Channels, MicrochannelPlate
from msdesign.components.part.part import Part
from msdesign.fields.drive import StaticDrive
from msdesign.geometry.electrodes import AxialPotential, Body
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.geometry.solids import Cylinder, bored
from msdesign.measurement.response import JointResponse, Output, ResponseScope, ResponseTable, check_chain
from msdesign.model_io import Contents, open_model, save_model
from msdesign.particles.release import ParticleRelease
from msdesign.physics.species import ELEMENTARY_CHARGE_C as E, electron, ion
from msdesign.tracing.motion import MotionOrigin
from msdesign.tracing.observations import Observation
from msdesign.tracing.terminal import BoundaryEvent, Contact, State, StopReason, TrackEnd

TARGET = ("first", "plate")
FACE = ObservationPlane.axial("active", 0., "first", radius_m=.001)
SCOPE = ResponseScope("incident", "pulse", (("first", "conversion"), ("first", "gain")), "800V", "fixture")


def motion(numbers=(2, 7), *, at=4., trial="a", kind="count", weights=None, species=None):
    n = len(numbers)
    s = ParticleRelease(species or ion(100, 2), numbers, np.ones(n) if weights is None else weights,
                        np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3)), weight_kind=kind,
                        weight_basis="calibration", cohort="pulse")
    contact = BoundaryEvent(at, "electrode", "selection", TARGET)
    ends = [TrackEnd.at_state(i, StopReason.CONTACT, at, (0., 0., -.001), (0.,)*3, boundary=contact)
            for i in numbers]
    rows = [(i, t, FACE.center_m, (0., 0., sign*12.), 0, sign, visit)
            for i in reversed(numbers) for t, sign, visit in ((1., -1, 1), (2., 1, 1), (3., -1, 2))]
    return Observation.from_crossings(s, (FACE,), rows, ends, method="test", origin=MotionOrigin(s, trial))


def test_translate_only_independent_passes_with_equivalent_supplies():
    from msdesign.compute.replay import ReplayBasis, ReplayPass, translated_arrivals
    from msdesign.fields.drive import RFDrive, PulseDrive
    from msdesign.fields.wiring import DriveTable

    obs = motion(at=4.)
    hits = Incidents(observation=obs, plane=FACE)
    basis = ReplayBasis("same phase", "independent vacuum", "same geometry", None)
    def shift(dt, extra, independent=True):
        drives = DriveTable({TARGET: RFDrive(10., 2.e6), ("gun", "supply"): extra})
        original = ReplayPass(obs.source, basis, (), (), observation=obs, drives=drives)
        return translated_arrivals(original, hits, obs.source.shifted(time_s=dt), shift_s=dt,
                                   basis=basis, drives=drives, stationary_independent=independent)
    np.testing.assert_array_equal(shift(5.e-7, StaticDrive(2.)), hits.time_s+5.e-7)
    for args in [(1.25e-7, StaticDrive(2.)), (5.e-7, PulseDrive(1., 0., 3.)),
                 (5.e-7, StaticDrive(2.), False)]:
        with pytest.raises(ValueError):
            shift(*args)


def test_incidents_are_rederived_from_one_trial_and_physical_scope():
    obs = motion()
    a = Incidents(observation=obs, target=TARGET, plane=FACE, crossing=2, gate_s=(3., 5.), offset_m=.001)
    b = replace(a, observation=motion(at=6., trial="b"))
    assert a.entrance_rows.tolist() == [5, 2] and a.entrance(0).velocity_m_s[2] == -12
    assert a.time_s.tolist() == [4., 4.] and not b.rows.size
    assert not replace(a, crossing=1).rows.size
    tied = replace(obs, time_s=[1., 3., 3., 1., 2., 3.])
    assert replace(a, observation=tied).outcomes.missing_ids.tolist() == [7]
    assert not replace(a, target=("second", "plate")).rows.size
    with pytest.raises(ValueError):
        replace(a, rows=b.rows)
    with pytest.raises(TypeError):
        linear_response(a, hits=b.outcomes)
    assert replace(a, absorbed=True).outcomes.missing_ids.tolist() == [2, 7]
    no_pos = replace(obs, ends=(replace(obs.ends[0], last=None), obs.ends[1]))
    assert replace(a, observation=no_pos).outcomes.missing_ids.tolist() == [2]
    body = Incidents(observation=no_pos, target=TARGET)
    assert len(body.rows) == 2
    with pytest.raises(ValueError):
        body.entrance(0)
    with pytest.raises(ValueError):
        Incidents(observation=replace(obs, source=replace(obs.source, role="reference"), origin=None), target=TARGET)


def test_actual_incident_velocity_repeats_and_signed_collection():
    obs = motion(weights=[2., 3.])
    history = tuple(Contact(2, BoundaryEvent(t, "electrode", "selection", TARGET, reflected=t<4),
                            State(t, FACE.center_m, (0, 0, -5)), ("plate", "top"), FACE.normal, act)
                    for t, act in [(1., "reflect"), (4., "absorb")])
    hits = Interactions(trace=SimpleNamespace(observation=obs, contacts=history), target=TARGET)
    assert len(hits.rows) == 2 and hits.totals.parents.count == 1
    assert replace(hits, action="reflect").entrance(0).velocity_m_s[2] == -5
    inward = Incidents(observation=obs, plane=FACE)
    assert inward.totals.event_yield == 2 and inward.totals.parent_fraction == 1
    outward = replace(inward, direction=1)
    balance = collection(inward, outward, closed=True)
    assert balance.complete and balance.known_c/E == pytest.approx(10)
    cutoff = tuple(TrackEnd.at_state(i, StopReason.DURATION, 4., (0.,)*3, (0.,)*3)
                   for i in obs.source.particle_id)
    partial = replace(inward, observation=replace(obs, ends=cutoff))
    assert not collection(partial, replace(partial, direction=1), closed=True).complete
    with pytest.raises(ValueError):
        collection(inward, replace(outward, observation=motion(trial="other")))
    with pytest.raises(ValueError):
        collection(Incidents(observation=obs, target=TARGET))
    body = Incidents(observation=obs.with_absorbing_electrodes([TARGET]), target=TARGET, absorbed=True)
    assert collection(body, duration_s=2.).known_a/E == pytest.approx(5.)
    assert collection(body, effective_c=-.5*E).known_c/E == pytest.approx(-2.5)
    other = motion(kind="rate", species=electron())
    e = replace(body, observation=other.with_absorbing_electrodes([TARGET]))
    assert collection(e).known_a/E == -2 and collection(e).known_c is None
    with pytest.raises(ValueError):
        collection(e, duration_s=1.)
    for kind in ("importance", "relative"):
        with pytest.raises(ValueError):
            collection(replace(body, observation=motion(kind=kind).with_absorbing_electrodes([TARGET])))


def test_fixed_poisson_and_individual_correlated_outputs_replay():
    def counts(numbers, law):
        events = Incidents(observation=motion(numbers, weights=np.full(len(numbers), 10.)), target=TARGET)
        result = independent_counts(events, response=SCOPE, efficiency=.4, population=law,
                                    seed=17, sample_group="pulse")
        assert result.events is events and result.population == law
        return result.counts
    for law, var in (("fixed", 2.4), ("poisson", 4.)):
        x = counts(range(1800), law)
        np.testing.assert_array_equal(x[:4], counts([3, 2, 1, 0], law)[::-1])
        assert abs(x.mean()-4) < .18 and abs(x.var()-var) < .5
    joint = JointResponse(SCOPE, "incident", ((), (Output("left", .2, E), Output("right", .3, 3*E, (1., 0.)))))
    settings = dict(operating_point="800V", scope="hardware", seed=0, sample_group="shot-1")
    events = Incidents(observation=motion(range(15)), plane=FACE)
    mean = linear_response(events, response=SCOPE, efficiency=lambda group, i: joint.probability,
                           delay_s=0., jitter_s=0., window_s=(0., 4.), gates_s=None)
    assert mean.expected_weight.sum() == 15 and mean.events is events
    charges = mean.expected_charge(("first", "left"), E)
    assert charges.scope == "expectation" and charges.charge_c.sum() == pytest.approx(15*E, abs=1e-30)
    assert np.all(np.diff(charges.time_s) >= 0)
    with pytest.raises(ValueError):
        replace(charges, charge_c=None)
    for kind in ("relative", "importance", "rate"):
        incident = Incidents(observation=motion(kind=kind), plane=FACE)
        weighted = linear_response(incident, response=SCOPE, efficiency=.5, delay_s=0., jitter_s=0.,
                                   window_s=(0., 4.), gates_s=None)
        with pytest.raises(ValueError):
            weighted.expected_charge(("first", "left"), E)
    with pytest.raises(ValueError):
        other = replace(SCOPE, effects=(("second", "conversion"),))
        sample_outputs(events, replace(joint, scope=other), **settings)
    sample = sample_outputs(events, joint, **settings)
    assert joint.probability == .5 and set(sample.sample_rows) == {0, 1}
    left, slots = sample.channel("left")
    right, paired = sample.channel("right")
    assert left.scope == "hardware" and left.channel == ("first", "left")
    assert slots == tuple((i, 0) for i, _ in paired)
    np.testing.assert_allclose(right.time_s-left.time_s, .1)
    np.testing.assert_array_equal(right.charge_c, 3*left.charge_c)
    for i, j, t, out in sample.outputs():
        assert sample.sample_rows[i] == 1 and out.channel == ("left", "right")[j]
        assert t == events.time_s[i] + out.delay_s
    chosen = replace(events, crossing=2)
    with pytest.raises(ValueError):
        sample_outputs(chosen, joint, **settings)
    restricted = sample_outputs(chosen, joint, **dict(settings, scope="selected"))
    np.testing.assert_array_equal(restricted.sample_rows, sample.sample_rows[1::2])
    with pytest.raises(ValueError):
        sample_outputs(Incidents(observation=motion(weights=[1, 2]), target=TARGET), joint, **settings)
    with pytest.raises(ValueError):
        _ = replace(joint, denominator="triggered").probability


def test_response_scope_mixture_and_bounded_coordinates(tmp_path):
    chain = ResponseScope("pulse", "trigger", (("adc", "threshold"),), "threshold-A", "measurement")
    check_chain(SCOPE, chain)
    with pytest.raises(ValueError):
        check_chain(SCOPE, replace(chain, effects=(("first", "gain"),)))
    check_chain(SCOPE, replace(chain, effects=(("second", "gain"),)))
    assert mixture_response([.5, .5], [.2, .8], [10., 40.]) == pytest.approx((.5, 17., 34.))
    table = ResponseTable(SCOPE, (("energy", "J", (E, 2*E)), ("angle", "rad", (0., .1))),
                          "probability", "1", "incident", [[0., .2], [.8, 1.]])
    position = {("energy", "J"): 1.5*E, ("angle", "rad"): .05}
    assert table.at(position, operating_point="800V", interpolation="linear") == pytest.approx(.5)
    table = replace(table, valid=[[True, True], [True, False]])
    with pytest.raises(ValueError, match="Missing"):
        table.at(position, operating_point="800V", interpolation="linear")
    assert table.at({("energy", "J"): E, ("angle", "rad"): 0.},
                    operating_point="800V", interpolation="exact") == 0.
    for x, p, kind in ((3., "800V", "linear"), (1., "900V", "linear"), (1., "800V", "exact")):
        with pytest.raises(ValueError):
            table.at(position | {("energy", "J"): x*E}, operating_point=p, interpolation=kind)
    with pytest.raises(ValueError):
        replace(table, denominator="successful")
    joint = JointResponse(SCOPE, "incident", ((), (Output("one", 1.e-9, E),)))
    path = tmp_path/"experiment.msd.json"
    save_model(path, Contents(dict(efficiency=table, samples=joint)))
    reopened = open_model(path).items
    np.testing.assert_array_equal(reopened["efficiency"].values, table.values)
    np.testing.assert_array_equal(reopened["efficiency"].valid, table.valid)
    assert reopened["samples"] == joint and reopened["samples"].scope is reopened["efficiency"].scope


def test_blind_collector_floor_taper_step_and_separate_suppressor():
    from msdesign.adapters.simion.grid import project_grid
    from msdesign.assemblies.measurements import sites

    cup = FaradayCup(.003, .004, ((0., .002), (.001, .002), (.001, .0015), (.003, .001)))
    floor = sites(cup)["floor"]
    assert floor.frame.translation_m[2] == -.003 and floor.radius_m == .001
    planar = sites(PlanarCollector(Cylinder(.003, .001), offset_m=.0003))
    assert planar["incident"].frame.translation_m[2] == .0003
    assert planar["active"].frame == Placement() and planar["active"].radius_m == .003
    ring = Part((Body("ring", bored(Cylinder(.003, .0005), Cylinder(.001, .0005))),), group="bias")
    body = cup.electrodes[0].body
    assert not body.contains([0., 0., -.0029]) and body.contains([0., 0., -.0031])
    assert not body.contains([.00175, 0., -.0009]) and body.contains([.00175, 0., -.0011])
    assert body.contains([.0014, 0., -.002]) and not body.contains([.0011, 0., -.002])
    assembly = Assembly((Mount("cup", cup, Placement()),
                         Mount("suppressor", ring, Placement(translation_m=(0., 0., .001)))))
    from msdesign.assemblies.measurements import readout_group
    from msdesign.fields.weighting import Weighting
    geo, w = assembly.electrical("receiver")
    inputs = (("cup", "collector"), ("suppressor", "bias"))
    group = readout_group(assembly, ("card", "diff"), inputs)
    assert group.inputs == inputs
    incomplete = Assembly((*assembly.mounts, Mount("spare", geometry_only(ring))))
    assert readout_group(incomplete, group.name, inputs) == group
    with pytest.raises(ValueError, match="pickup"):
        readout_group(assembly, group.name, (("missing", "collector"),))
    pickup = Weighting.installed(geo, inputs[0], problem="cup:vacuum")
    assert pickup.excitation().voltages_v(0.) == {inputs[0]: 1., inputs[1]: 0.}
    d = w.bind({("cup", "collector"): StaticDrive(0.), ("suppressor", "bias"): StaticDrive(-80.)})
    grid = project_grid(geo, pitch_m=.00025, drives=d, ideal_grids=())
    bottom = np.rint((np.array([0., 0., -.003])-grid.origin_m)/grid.pitch_m).astype(int)
    assert grid.nodes[tuple(bottom)] == grid.groups["cup", "collector"]
    assert not grid.nodes[tuple(bottom + [0, 0, 1])]
    with pytest.raises(ValueError):
        replace(cup, length_m=.003)


def test_two_plates_share_design_and_preserve_local_axes_graded_terminals_and_delivery(tmp_path):
    from msdesign.adapters.simion.grid import profiles, project_grid
    from msdesign.adapters.simion.delivery import write_inputs
    from msdesign.adapters.comsol.delivery import write_inputs as comsol_inputs
    from msdesign.application.conditions import Study
    from msdesign.application.studies import parameters

    p = AxialPotential("input", "output", ((0., 0.), (.5, .25), (1., 1.)))
    active = ObservationPlane.axial("sensitive", 0., inner_radius_m=.0005, radius_m=.0016)
    c = Channels(6.e-6, 7.5e-6, np.deg2rad(5.), 0., .60)
    m = MicrochannelPlate(Cylinder(.002, .001), active, .0001, .00015, c, .0005, p, "rim and bore")
    with pytest.raises(ValueError, match="output"):
        replace(m, active=replace(active, name="output"))
    thick = replace(m, plate=Cylinder(.002, .002))
    assert thick.frames["output"].translation_m[2] == thick.coatings[1].center_m[2] == -.002
    zero = replace(m, input_margin_m=0, channels=replace(c, tilt_rad=0))
    axes = parameters(zero, None, Study())
    assert axes["design.input_margin_m"] == axes["design.channels.tilt_rad"] == 0.
    assert c.triangular_area_ratio == pytest.approx(.580416, abs=1.e-6)
    assert m.coatings[0].radius_m == .0019 and m.coatings[1].normal == (0., 0., -1.)
    assert not m.bodies[0].contains([0., 0., -.0005])
    inverted = Placement(np.diag([1., -1., -1.]), translation_m=(0., 0., .001))
    v = inverted.vector(c.direction)
    assert c.angle_rad(v, placement=inverted) == pytest.approx(0.)
    turned = Placement(np.diag([-1., -1., 1.]))
    assert c.angle_rad(c.direction, placement=turned) == pytest.approx(2*c.tilt_rad)
    a, b = m.pore_axis((.001, 0.), placement=inverted)
    assert b[2] == pytest.approx(.002)
    assert np.linalg.norm(b-a) == pytest.approx(c.path_m(.001)[0])
    with pytest.raises(ValueError, match="leaves"):
        m.pore_axis((-.00051, 0.), placement=inverted)
    pair = Assembly((Mount("first", m, Placement()), Mount("second", m, inverted)))
    geo, w = pair.electrical("pair")
    from msdesign.assemblies.measurements import readout_group
    from msdesign.fields.weighting import Weighting
    with pytest.raises(ValueError, match="wall"):
        Weighting.installed(geo, ("first", "input"), problem="biased wall")
    sample = JointResponse(SCOPE, "incident", ((Output("anode", .1, E),),))
    readout_group(pair, ("card", "one"), (("first", "anode"),), responses=(sample,))
    pickup = ("rack", "trigger")
    inputs = (("first", "anode"), pickup)
    args = pair, ("card", "one"), inputs
    with pytest.raises(ValueError, match="Unknown"):
        readout_group(*args, responses=(sample,))
    assert readout_group(*args, responses=(sample,), external=(pickup,)).inputs == inputs
    with pytest.raises(ValueError, match="external"):
        readout_group(*args, external=inputs)
    missing = replace(SCOPE, effects=(("missing", "conversion"), ("first", "gain")))
    with pytest.raises(ValueError, match="installed owner"):
        readout_group(*args, responses=(replace(sample, scope=missing),), external=(pickup,))
    with pytest.raises(ValueError):
        readout_group(pair, ("card", "one"), (("second", "anode"),), responses=(sample,))
    drives = w.bind({(k, t): StaticDrive(u+shift) for k, shift in [("first", 0.), ("second", 200.)]
                     for t, u in [("input", -800.), ("output", 0.)]})
    assert m.bias_v(drives, instance="second", time_s=0.) == 800.
    assert p.potential_v(geo.members[1][1].body, [.001, 0., .0015],
                         front_v=-600., back_v=200.) == pytest.approx(-400.)
    grid = project_grid(geo, pitch_m=.000125, drives=drives, ideal_grids=(), required_bores=pair.required_bores)
    assert set(pair.required_bores) == set(grid.open_bores) == {("first", "plate"), ("second", "plate")}
    for a, b, step, base, curve, _, _, front, back in profiles(grid.gem):
        for tag, depth, index in ((a, 0., front), (b, 1., back)):
            first = np.unravel_index((grid.nodes == tag).T.argmax(), grid.nodes.T.shape)[::-1]
            assert list(first) == index and base + np.dot(step, index) == pytest.approx(depth)
    assert len(profiles(grid.gem)) == 2
    with pytest.raises(ValueError):
        project_grid(geo, pitch_m=.000125, surface="fractional")
    path = tmp_path/"plates.msd.json"
    save_model(path, Contents(dict(pair=pair, geometry=geometry_only(pair))))
    read = open_model(path).items
    assert read["pair"].extract("first") == m
    bare = read["geometry"].extract("second")
    assert bare.bodies == m.bodies and bare.boundary is None
    with pytest.raises(ValueError):
        read["geometry"].electrical("incomplete")
    for label in ("si", "fe"):
        (tmp_path/label).mkdir()
    write_inputs(tmp_path/"si", grid, drives)
    assert (tmp_path/"si"/"prepare.lua").exists() and (tmp_path/"si"/"prepare_config.lua").exists()
    comsol_inputs(tmp_path/"fe", geo, (), drives)
    text = (tmp_path/"fe"/"README.md").read_text(encoding="utf-8")
    assert text.count("all exterior faces") == 2 and "ms_V4" in text
