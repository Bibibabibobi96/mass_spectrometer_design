from dataclasses import replace

import numpy as np
import pytest

from msdesign.analysis.beam.passage import ordered_arrivals
from research.rf_ip_mr.run import IP_COMPATIBLE_FRAME
from msdesign.components.ion_processor import (
    ElectrodeChange, Extraction, extraction_wiring, dual_pressure,
    two_pressure_design,
)
from msdesign.components.ion_processor.capture import functional_checks, occupancy_trigger, outcomes, retained_ids
from msdesign.components.ion_processor.confinement import axial_wells
from msdesign.fields.timing import Timing
from msdesign.geometry.shapes import ObservationPlane, check_connection
from msdesign.geometry.placement import Placement
from msdesign.particles import ParticleRelease
from msdesign.particles.streams import particle_rng, particle_rngs
from msdesign.physics import ELEMENTARY_CHARGE_C, ion
from msdesign.tracing.crossings import observe_tracks
from msdesign.tracing.observations import Observation
from msdesign.tracing.motion import MotionOrigin, PrefixCheck, SampledTrack
from msdesign.tracing.terminal import Loss, State, StopReason, TrackEnd
from msdesign.tracing.snapshots import Snapshots, SampleStatus


def release():
    return ParticleRelease(ion(524, 1), [11, 23], [2, 5], [0, 2],
                           np.zeros((2, 3)), np.zeros((2, 3)))


def test_ip_independent_physical_slits_clearance_and_connection_groups():
    frames = two_pressure_design().frames
    assert frames["entrance"].rotation[:, 2] == pytest.approx((1., 0., 0.))
    assert frames["extraction"].rotation[:, 2] == pytest.approx((0., 1., 0.))
    assert frames["extraction"].translation_m == pytest.approx((.04, .0035, 0.))
    d = two_pressure_design()
    parts = {e.body.name: e for e in d.electrodes}
    assert len(parts) == len(d.electrodes) == 22
    assert {("trap", e.group) for e in parts.values()} == set(extraction_wiring("trap").rows)
    for z, metal in ((0., False), (.00045, True)):
        assert bool(parts["pull"].body.contains((d.extraction_x_m, .00225, z))) == metal
        assert bool(parts["low_shield"].body.contains((d.extraction_x_m, .00325, z))) == metal
    change = replace(d, shield_slit_m=(.008, .001))
    changed = {e.body.name: e for e in change.electrodes}
    assert changed["pull"] == parts["pull"]
    assert not changed["low_shield"].body.contains((d.extraction_x_m, .00325, .00045))
    assert not parts["entrance"].body.contains((-.10025, 0., 0.))
    with pytest.raises(ValueError, match="clearances"):
        replace(d, split_half_gap_m=d.auxiliary_thickness_m/2)


def test_ip_lengths_and_extraction_shift_move_only_the_intended_features():
    base = two_pressure_design()

    def parts(ip):
        assert ip.frames["pressure_split"] == ip.measurement_sites["pressure_split"].frame
        assert ip.frames["pressure_split"].translation_m[0] == ip.split_m == 0.
        assert ip.frames["hp_start"].translation_m[0] == -ip.high_m
        assert ip.frames["end"].translation_m[0] == ip.low_m
        return {b.name: b for b in ip.bodies}

    hp = replace(base, high_m=.120)
    lp = replace(base, low_m=.070)
    a, b, c = map(parts, (base, hp, lp))
    for name, body in a.items():
        if body.bounds_m[1][0] < 0:
            assert b[name] != body == c[name]
        elif body.bounds_m[0][0] > 0:
            assert b[name] == body != c[name]
        else:
            assert b[name] == body == c[name]
    shifted = replace(lp, extraction_offset_m=-.006, gap_m=.0007, split_gap_m=.002)
    s = parts(shifted)
    for name, expected in (("high_y_plus", (-.0993, -.001)), ("corner_minus_0", (-.0993, -.001)),
                           ("split_insulator", (-.001, .001)), ("side_minus_1", (.001, .0693)),
                           ("push", (.001, .0693)), ("pull", (.001, .0693)),
                           ("outer_plus", (.002, .068)), ("inner_plus", (.02775, .03025))):
        assert [p[0] for p in s[name].bounds_m] == pytest.approx(expected)
    for frame in ("extraction", "trap"):
        assert shifted.frames[frame].translation_m[0] == pytest.approx(.029)
    for name, y in (("pull", .00225), ("low_shield", .00325)):
        assert not s[name].contains((.029, y, 0.))
        assert s[name].contains((.035, y, 0.))
    for offset in (-.030, .0303):
        with pytest.raises(ValueError, match="Slit"):
            replace(shifted, extraction_offset_m=offset)
    with pytest.raises(ValueError, match="Inner"):
        replace(shifted, inner_length_m=.057)
    with pytest.raises(ValueError, match="outer"):
        replace(shifted, outer_inset_m=(.03, .002))


def test_ip_enclosure_closes_all_three_insulating_gaps_and_the_low_pressure_end():
    base = two_pressure_design()
    d = replace(base, shield_half_size_m=(.004, .003), shield_thickness_m=.0007, gap_m=.0006)
    parts = {b.name: b for b in d.bodies}
    assert len(parts) == 25 and len(d.mechanical_bodies) == 3
    assert d.frames["entrance"].translation_m == pytest.approx((-.1007, 0., 0.))
    assert d.frames["extraction"].translation_m == pytest.approx((.04, .0047, 0.))
    order = ("entrance", "entrance_insulator", "high_shield", "split_insulator",
             "low_shield", "end_insulator", "end")
    last = -.1007
    for name in order:
        body = parts[name]
        lo, hi = body.bounds_m
        assert lo == pytest.approx((last, -.0047, -.0037))
        assert hi[1:] == pytest.approx((.0047, .0037))
        x = (lo[0]+hi[0])/2
        assert body.contains((x, 0., 0.)) == (name == "end")
        for y, z in ((0., .0033), (0., -.0033), (-.0043, 0.), (.0043, .0033)):
            assert body.contains((x, y, z))
        assert body.contains((x, .0043, 0.)) == (name != "low_shield")
        last = hi[0]
    assert last == pytest.approx(.0807)
    assert parts["entrance"].contains((-.1003, .0011, 0.))
    assert parts["low_shield"].contains((.04, .0043, .00045))
    thick = replace(d, shield_thickness_m=.02)
    shell = next(b for b in thick.bodies if b.name == "low_shield")
    assert shell.contains((.04, -.005, 0.)) and not shell.contains((.04, .005, 0.))
    assert set(parts)-set(d.editable_electrodes) == set(order)
    for name in ("entrance", "high_shield", "low_shield", "end"):
        with pytest.raises(ValueError, match="enclosure"):
            replace(d, changes=(ElectrodeChange(name, adjustment=Placement(translation_m=(0., 0., .0001))),))
    with pytest.raises(ValueError, match="Slit"):
        replace(d, shield_slit_m=(.008, .0062))
    with pytest.raises(ValueError, match="aperture"):
        replace(d, entrance_radius_m=.0031)
    assert replace(d, changes=(ElectrodeChange("pull", .001),)).frames == d.frames
    with pytest.raises(ValueError, match="shield"):
        replace(d, changes=(ElectrodeChange("high_z_plus", .001),))


def test_ip_edits_check_installed_extrema_against_shield_and_end_plates():
    from msdesign.geometry.solids import Cylinder

    d = replace(two_pressure_design(), high_m=.010, low_m=.014)
    for name, shift in (("pull", (0., .0011, 0.)), ("push", (.0005, 0., 0.)),
                        ("corner_minus_0", (-.001, 0., 0.)), ("outer_plus", (0., 0., .001))):
        with pytest.raises(ValueError, match=f"{name}.*shield"):
            replace(d, changes=(ElectrodeChange(name, adjustment=Placement(translation_m=shift)),))
    with pytest.raises(ValueError, match="inner_plus.*shield"):
        replace(d, changes=(ElectrodeChange("inner_plus", shape=Cylinder(.0001, .002)),))
    c, s = np.cos(.3), np.sin(.3)
    rotation = ((1., 0., 0.), (0., c, -s), (0., s, c))

    def tilted(shift):
        pose = Placement(rotation, (0., shift, 0.))
        return replace(d, changes=(ElectrodeChange("pull", -.0004, pose),))

    # The rotated box exceeds 3 mm in both cases. The true maximum is inside the curved edge.
    peak = d.aperture_m+c*d.wall_m+(s*d.blade_half_width_m)**2/(4*c*.0004)
    assert peak+.00044 < .003 < peak+.00049
    pull = next(b for b in tilted(.00044).bodies if b.name == "pull")
    assert pull.bounds_m[1][1] > .003
    with pytest.raises(ValueError, match="pull.*shield"):
        tilted(.00049)


def test_ip_electrode_edits_preserve_connections_and_active_stock_dimensions():
    from msdesign.geometry.solids import Cylinder

    base = two_pressure_design()
    fixed = {e.body.name: ElectrodeChange(e.body.name, shape=e.body.shape) for e in base.electrodes
             if e.body.name in base.editable_electrodes}
    one = replace(base, changes=(fixed["outer_plus"],))
    tuned = replace(one, outer_inset_m=(.008, .006))
    assert [b.body.name for a, b in zip(one.electrodes, tuned.electrodes, strict=True) if a != b] == ["outer_minus"]
    all_fixed = replace(base, changes=tuple(fixed.values()))
    assert all_fixed.inactive_inputs() == {
        "pull_slit_m", "wall_m", "outer_inset_m", "outer_radii_m", "corner_radii_m", "inner_length_m"}
    assert all_fixed.electrodes == base.electrodes
    assert replace(all_fixed, inner_radius_m=.0013).electrodes != all_fixed.electrodes
    omitted = replace(all_fixed, outer_inset_m=(.04, .04))
    with pytest.raises(ValueError, match="outer"):
        replace(omitted, changes=())
    offset = Placement(translation_m=(0., 0., .0001))
    rod = Cylinder(.0001, .0002)
    edited = replace(base, changes=(ElectrodeChange("inner_plus", shape=rod, adjustment=offset),))
    for old, new in zip(base.electrodes, edited.electrodes, strict=True):
        if new.body.name == "inner_plus":
            assert old.group == new.group and new.body.shape == rod
            assert new.body.placement.translation_m == pytest.approx(old.body.placement.translation_m+offset.translation_m)
        else:
            assert old == new
    assert edited.frames == base.frames
    for invalid in ((ElectrodeChange("guide_0"),), (ElectrodeChange("pull"),)*2,
                    (ElectrodeChange("outer_plus", .0001),), (ElectrodeChange("pull", -base.aperture_m),)):
        with pytest.raises(ValueError):
            replace(base, changes=invalid)
    with pytest.raises(ValueError):
        ElectrodeChange("pull", .0001, shape=rod)


def test_adjacent_curved_blades_can_collide_inside_a_clear_shell():
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import checked_solids
    from msdesign.assemblies.assembly import as_assembly
    from msdesign.adapters.comsol.geometry import measurement_targets

    changes = tuple(ElectrodeChange(name, -.0014) for name in ("high_y_plus", "high_z_plus"))
    model = replace(two_pressure_design(), high_m=.01, low_m=.014, changes=changes)
    geometry, _ = as_assembly(model).electrical("IP")
    chosen, _ = measurement_targets(geometry, sample_atol_m=0.)
    with pytest.raises(ValueError, match="high_y_plus.*high_z_plus"):
        checked_solids(replace(geometry, members=chosen))


def test_curved_ip_preserves_projected_thickness_and_through_slit():
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery.solids import build_bodies

    d = replace(two_pressure_design(), extraction_offset_m=.01,
                changes=(ElectrodeChange("pull", .0001), ElectrodeChange("push", -.0001)))
    parts = build_bodies({e.body.name: e.body for e in d.electrodes if e.body.name in ("pull", "push")})
    for name, sign in (("pull", 1), ("push", -1)):
        plate = parts[name]
        assert plate.isValid() and len(plate.Solids()) == 1
        assert plate.Volume() == pytest.approx((79*2 - (8*.8 if name == "pull" else 0))*.5)
        # At half width the displacement is a quarter of the specified edge sag (CAD in mm).
        y = sign*2+.025
        assert not plate.isInside((50., y-sign*.001, .5))
        assert plate.isInside((50., y+sign*.001, .5))
        assert plate.isInside((50., y+sign*.499, .5))
        assert not plate.isInside((50., y+sign*.501, .5))
    assert not parts["pull"].isInside((50., 2.25, 0.))
    assert parts["pull"].isInside((40., 2.25, 0.))


def test_axial_well_uses_signed_energy_and_detects_secondary_minima():
    from msdesign.physics.kinematics import BOLTZMANN_J_K
    x = np.array([-.002, -.0002, .0005, .001])
    potential = 4000+1e5*(x-.0001)**2
    for sign in (-1, 1):
        particle = ion(524, sign)
        well, = axial_wells(particle, x, sign*potential, temperature_k=300)
        assert well.position_m == pytest.approx(.0001)
        assert well.left_barrier_j/ELEMENTARY_CHARGE_C == pytest.approx(.441)
        assert well.right_barrier_j/ELEMENTARY_CHARGE_C == pytest.approx(.081)
        assert well.stiffness_n_m/ELEMENTARY_CHARGE_C == pytest.approx(2e5)
        assert well.thermal_sigma_m**2*well.stiffness_n_m/(BOLTZMANN_J_K*300) == pytest.approx(1)
    range_array = np.arange(5)
    assert len(axial_wells(ion(100, 1), range_array, [3, 0, 3, 1, 3], temperature_k=0)) == 2
    assert not axial_wells(ion(100, 1), range_array, [2, 1, 1, 2, 3], temperature_k=0)


def test_residence_includes_returns_without_inventing_final_exit():
    from msdesign.analysis.beam.population import residence
    visits = residence(window_s=(0, 10), initially_inside=False, times_s=[1, 3, 5], entering=[True, False, True])
    assert visits.intervals_s == ((1, 3), (5, 10)) and visits.open_at_end and visits.observed_s == 7
    with pytest.raises(ValueError, match="crossing"):
        residence(window_s=(0, 10), initially_inside=True, times_s=[1, 3], entering=[True, False])


def test_ip_quench_uses_the_same_clock_for_scalar_types():
    from msdesign.fields.drive import RFDrive, StaticDrive, SampledDrive
    from msdesign.fields.wiring import Wiring

    rf = RFDrive(50, np.float32(1e6), waveform="cosine")
    point = dict(capture_hp_offset_v=8, hp_aux_capture_relative_v=3, hp_transfer_offset_v=0, capture_lp_offset_v=0, lift_v=10,
                 extraction_pull_relative_v=-300, extraction_push_relative_v=300,
                 hp_aux_transfer_relative_v=0, lp_outer_relative_v=0, lp_inner_relative_v=0,
                 entrance_lens_v=0, end_lens_relative_v=0, extraction_shield_relative_v=0)
    t = np.float32(2e-6)
    conditions = Extraction(rf=rf, delay_cycles=1, capture_end_s=0.,
                            transfer_end_s=1e-6, lift_end_s=2e-6, **point)
    table, pulse = conditions.resolve("trap", quench_s=1e-6)
    assert pulse == 2e-6
    before = table.voltages_v(t)
    assert before == table.voltages_v(float(t))
    assert before["trap", "E05"] == pytest.approx(10.)
    assert before["trap", "E07"] == pytest.approx(-40.)
    assert table.voltages_v(pulse)["trap", "E05"] == table.voltages_v(pulse)["trap", "E07"] == -290.
    assert table.voltages_v(1.25e-6)["trap", "E10"] == pytest.approx(1.5625)
    assert table.voltages_v(-1e-6)["trap", "E09"] == 11.
    control, time = conditions.resolve("trap", quench_s=None)
    assert time is None and control.voltages_v(pulse)["trap", "E05"] == pytest.approx(60.)
    # A zero crossing alone cannot prove the gate was applied.
    for when, on, off in ((1e-6, 50., 0.), (1.25e-6, 1.5625, 1.5625), (2e-6, 60., -290.)):
        assert control.voltages_v(when)["trap", "E05"] == pytest.approx(on)
        assert table.voltages_v(when)["trap", "E05"] == pytest.approx(off)
    assert not {("trap", "E01"), ("trap", "E02")}.intersection(table.groups)
    assert table.voltages_v(2e-6)["trap", "E04"] == pytest.approx(-50.)
    assert table.voltages_v(2e-6)["trap", "E08"] == pytest.approx(310.)
    assert len(table.channels) == len(table.groups) == 13
    tail = SampledDrive([0, .1e-6, .2e-6], [50, -3, 0], 1e-6, 0, None, "linear", "zero", 1)
    delayed, when = replace(conditions, pulse_delay_s=.1e-6, hp_phase_rad=np.pi).resolve(
        "trap", quench_s=1e-6, primary_tail=tail)
    assert delayed.voltages_v(0)["trap", "E03"] == -50.
    assert delayed.voltages_v(1.1e-6)["trap", "E05"] == pytest.approx(-3+0.28)
    assert delayed.voltages_v(2e-6)["trap", "E07"] == pytest.approx(10.)
    assert delayed.voltages_v(when)["trap", "E07"] == pytest.approx(-290.)
    with pytest.raises(ValueError, match="shutdown trace"):
        conditions.resolve("trap", quench_s=None, primary_tail=tail)
    with pytest.raises(ValueError, match="lock"):
        table.updated({("trap", "hp_rf"): replace(rf, frequency_hz=2e6)})
    changed = table.updated({("trap", "outer"): StaticDrive(3.)})
    assert changed.voltages_v(pulse)["trap", "E10"] == 13.
    assert table.voltages_v(pulse)["trap", "E10"] == 10.
    other, _ = conditions.resolve("second", quench_s=None)
    pair = Wiring.join(extraction_wiring("trap"), extraction_wiring("second"))
    combined = pair.bind(table.channels | other.channels)
    assert combined.voltages_v(pulse)["second", "E05"] == 60.
    assert combined.voltages_v(pulse)["trap", "E05"] == -290.
    retuned = replace(conditions, rf=RFDrive(500, 3.7e6, waveform="cosine"), delay_cycles=.5,
                      capture_end_s=.0015, transfer_end_s=.006, lift_end_s=.0075, lift_v=4000,
                      extraction_push_relative_v=900, extraction_pull_relative_v=-900)
    working, kick = retuned.resolve("trap", quench_s=.0075)
    assert working.wiring == table.wiring
    assert (kick-.0075)*1e9 == pytest.approx(135.135135135, abs=1e-8)
    assert working.voltages_v(.0075)["trap", "E07"] == pytest.approx(3500.)
    assert working.voltages_v(.0075001)["trap", "E06"] == 4000.
    assert [working.voltages_v(kick)["trap", f"E0{i}"] for i in range(5, 9)] == [3100, 4900, 3100, 4900]


def test_original_and_conditional_denominators():
    summary = outcomes(release(), captured_ids=[11], extracted_ids=[11])
    assert summary.captured.count_ratio_to(summary.population) == .5
    assert summary.capture_fraction == summary.extraction_fraction == 2/7
    assert summary.conditional_extraction_fraction == 1.
    separate = outcomes(release(), captured_ids=[11, 23], extracted_ids=[23],
                        capture_axial_m=[0.13, 0.14], hp_interval_m=(0.03, 0.13))
    assert separate.captured == (1, 2.) and separate.extracted == (1, 5.)
    assert separate.conditional_extraction_fraction == 0.
    zero = outcomes(replace(release(), weight=[0, 1]), captured_ids=[11], extracted_ids=[11, 23])
    assert zero.both.count_ratio_to(zero.captured) == 1. and zero.conditional_extraction_fraction is None
    with pytest.raises(ValueError):
        outcomes(release(), captured_ids=[11], extracted_ids=[99])


def test_ip_six_functional_conditions():
    metrics = outcomes(release(), captured_ids=[11, 23], extracted_ids=[11, 23])
    acceptance = {
        "minimum_capture_fraction": 0.9, "minimum_extraction_fraction": 0.9,
        "max_hp_mean_kinetic_energy_ev": 1, "max_pre_extraction_axial_sigma_mm": 2,
        "minimum_extraction_mean_energy_ev": 3500, "maximum_extraction_mean_energy_ev": 4500,
    }

    def check(axial, hp=ELEMENTARY_CHARGE_C, metrics=metrics):
        return functional_checks(metrics, acceptance, hp_mean_energy_j=hp, axial_sigma_m=0.002,
                                 extraction_energy_j=4500 * ELEMENTARY_CHARGE_C,
                                 pre_extraction_axial_m=axial, lp_interval_m=(0.13, 0.21))

    assert len(check([0.17])) == 6 and all(check([0.17]).values())
    for weights, expected in (([19, 1], True), ([1, 19], False), ([0, 0], None)):
        subset = outcomes(replace(release(), weight=weights), captured_ids=[11], extracted_ids=[11])
        result = check([.17], metrics=subset)
        assert result["capture"] is result["extraction"] is expected
    assert check(None)["lp_occupation"] is None
    for axial in ([], [0.13], [0.21], [0.17, 0.22]):
        assert check(axial)["lp_occupation"] is False
    with pytest.raises(ValueError, match="(?i)nonnegative"):
        check([0.17], hp=-ELEMENTARY_CHARGE_C)


def test_occupancy_no_birth_before_clock_and_no_default_trigger():
    p = np.full((2, 2, 3), np.nan)
    mask = lambda position: position[..., 0] > 0
    def trigger(order):
        grid = Snapshots(release(), [0., 1.], order, p)
        return occupancy_trigger(grid, window_s=(0, 1), capture_mask=mask(p))

    with pytest.raises(ValueError, match="(?i)missing"):
        trigger([11, 23])
    p[:, 0] = 0.
    result = trigger([11, 23])
    assert result[0] is None
    assert not result[1].peak_times_s((0, 1)).size
    p[1, 1] = [1, 0, 0]
    with pytest.raises(ValueError, match="(?i)birth"):
        trigger([11, 23])
    p[:, 0] = np.nan
    p[0, 1] = 0.
    assert trigger([23, 11])[1].weights.tolist() == [0, 2]
    for wrong in ([11], [11, 11], [11, 99]):
        with pytest.raises(ValueError):
            trigger(wrong)

    # A different floating-point reduction order can change the selected time.
    beam = ParticleRelease(ion(524, 1), [1, 2, 3, 4], [1e16, 1, 1, 2], [0]*4,
                           np.zeros((4, 3)), np.zeros((4, 3)))
    samples = np.zeros((2, 4, 3))
    samples[0, [0, 1, 2], 0] = samples[1, [0, 3], 0] = 1.
    def choose(order):
        grid = Snapshots(beam, [1., 2.], beam.particle_id[order], samples[:, order])
        selected, series = occupancy_trigger(grid, window_s=(1, 2), capture_mask=mask(grid.position_m))
        assert series.peak_times_s((1, 2)).tolist() == [1., 2.]
        assert series.peak_times_s((1.5, 2)).tolist() == [2.]
        with pytest.raises(ValueError, match="(?i)window"):
            series.peak_times_s((1.1, 1.9))
        assert set(series.ids_at(1.)) == {1, 2, 3} and set(series.ids_at(2.)) == {1, 4}
        return selected, series.weights

    first, weights = choose([0, 1, 2, 3])
    second, permuted = choose([0, 1, 3, 2])
    assert first == second == 1.
    np.testing.assert_array_equal(weights, [1e16 + 2, 1e16 + 2])
    np.testing.assert_array_equal(weights, permuted)
    beam = replace(beam, role="reference")
    with pytest.raises(ValueError, match="(?i)diagnostic"):
        choose([0, 1, 2, 3])


def test_common_clock_snapshots_distinguish_loss_cutoff_and_missing(tmp_path):
    source = release()
    def samples(loss):
        origin = MotionOrigin(source)
        first = SampledTrack([0, 1], [[0,0,0], [1,0,0]], [[0,0,0], [1,0,0]],
                             TrackEnd(11, StopReason.CONTACT, complete=True, stop_s=1., loss=loss), origin=origin)
        second = SampledTrack([2, 3], [[0,0,0], [3,0,0]], [[0,0,0], [3,0,0]],
                              TrackEnd(23, StopReason.DURATION, complete=True, stop_s=4.), origin=origin)
        with pytest.raises(ValueError, match="(?i)cover birth"):
            observe_tracks(source, (first, second), [ObservationPlane.axial("probe", 1.)], method="linear")
        return Snapshots.from_tracks(source, (first, second), [0., 1., 2., 2.5, 3., 4.], max_gap_s=1.)

    grid = samples(Loss.ABSORBED)
    assert samples(None).status[2, 0] == SampleStatus.STOPPED
    assert grid.status[0, 1] == SampleStatus.NOT_BORN
    assert grid.status[1, 0] == SampleStatus.PRESENT
    assert grid.status[2, 0] == SampleStatus.LOST
    assert grid.status[-1, 1] == SampleStatus.MISSING
    assert grid.position_m[3, 1, 0] == 1.5
    from msdesign.store.codecs.snapshots import read_snapshots, write_snapshots
    path = tmp_path / "preflight.parquet"
    binding = dict(frame="ip", basis="preflight:1")
    write_snapshots(path, grid, **binding)
    restored = read_snapshots(path, source, ends=grid.ends, quantities="position", **binding)
    np.testing.assert_array_equal(restored.status, grid.status)
    subset = read_snapshots(path, source, ends=grid.ends, quantities="position", times_s=[0., 2.5], **binding)
    np.testing.assert_equal(subset.position_m, grid.at_times([0., 2.5]).position_m)
    with pytest.raises(ValueError, match="(?i)coverage"):
        read_snapshots(path, source, ends=grid.ends, quantities="position", times_s=[2.6], **binding)
    # A different cutoff can leave every recorded status identical.
    with pytest.raises(ValueError, match="(?i)termination"):
        read_snapshots(path, source, ends=(grid.ends[0], replace(grid.ends[1], stop_s=5.)),
                       quantities="position", **binding)
    with pytest.raises(ValueError, match="(?i)missing"):
        read_snapshots(path, source, ends=grid.ends, quantities="state", **binding)
    with pytest.raises(ValueError, match="(?i)source"):
        read_snapshots(path, source, ends=grid.ends, quantities="position", frame="ip", basis="other")
    trigger, region = occupancy_trigger(grid, window_s=(2., 3.), capture_mask=grid.position_m[..., 0] > 0)
    assert trigger == 2.5 and np.isnan(region.counts[-1])
    with pytest.raises(ValueError, match="(?i)missing"):
        occupancy_trigger(samples(None), window_s=(2., 3.), capture_mask=grid.position_m[..., 0] > 0)


def test_replay_needs_complete_preflight_and_keeps_original_samples():
    from msdesign.compute.ion_processor import capture_replay
    from msdesign.compute.replay import ReplayPass, ReplayBasis
    from research.rf_ip_mr.run import automatic, offline_example

    assert offline_example(window_s=(1e-6, 1e-6))["trigger_s"] == 1e-6

    calls, prefix = [], []
    position = np.zeros(3)

    basis = ReplayBasis("clock", "fixture-v1", "field-v1", None)
    stops = tuple(TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=4.) for pid in (11, 23))
    from msdesign.tracing.observations import Observation
    beam = release()
    observed = Observation.from_ends(beam, stops, method="fixture", origin=MotionOrigin(beam, "preview"))
    other = Snapshots(beam, [2.], beam.particle_id, np.ones((1, 2, 3)), ends=stops,
                      origin=MotionOrigin(beam, "replay"))
    with pytest.raises(ValueError, match="(?i)trial"):
        ReplayPass(beam, basis, (), (), observation=observed, snapshots=other)

    def trace(source, *, controls):
        quench_s = controls[0].actions[0].effective_s if controls else None
        calls.append(quench_s)
        if quench_s is not None:
            position[0] += 1.e-6
            prefix[0] = (11, State(1., position, np.zeros(3)))
        occupancy = Snapshots(source, [2.], source.particle_id, np.ones((1, 2, 3)))
        return ReplayPass(source, basis, controls, prefix, snapshots=replace(occupancy, ends=stops))

    options = dict(basis=basis, instance="ip2", placement=Placement(),
                   candidate_times_s=[2.], window_s=(0., 2.), in_capture_region=lambda p: p[..., 0] > 0,
                   selections=(), required_prefix_keys=[(11, 1.)],
                   position_atol_m=0., velocity_atol_m_s=0.)
    with pytest.raises(ValueError, match="(?i)increasing"):
        automatic(release(), trace, **(options | {"candidate_times_s": [2., 2.]}))
    assert not calls
    with pytest.raises(ValueError, match="(?i)Preflight"):
        automatic(release(), trace, **options)
    assert calls == [None]

    calls.clear()
    with pytest.raises(ValueError, match="(?i)candidate time"):
        automatic(release(), trace, **(options | {"candidate_times_s": [1., 2.]}))
    assert calls == [None]
    calls.clear()
    prefix.append((11, State(1., position, np.zeros(3))))
    with pytest.raises(ValueError, match="(?i)state mismatch"):
        automatic(release(), trace, **options)
    assert calls == [None, 2.]
    calls.clear()
    with pytest.raises(ValueError, match="(?i)birth"):
        automatic(release(), trace, **(options | {"required_prefix_keys": [(23, 1.)]}))
    with pytest.raises(ValueError, match="(?i)direction"):
        automatic(release(), trace, **(options | {"selections": [dict(plane="out", direction=0)]}))
    with pytest.raises(ValueError, match="(?i)tolerance"):
        automatic(release(), trace, **(options | {"position_atol_m": -1}))
    assert not calls

    def wrong_group(source, *, controls):
        return ReplayPass(replace(source, cohort="independent"), basis, controls, ())

    with pytest.raises(ValueError, match="(?i)population"):
        automatic(release(), wrong_group, **options)

    def replay(source, *, controls):
        if not controls:
            grid = Snapshots(source, [2.], source.particle_id, np.ones((1, 2, 3)), stops)
            return ReplayPass(source, basis, controls, prefix, grid)
        plane = ObservationPlane.axial("out", 0.)
        ends = tuple(TrackEnd(pid, StopReason.DOMAIN_EXIT, complete=True, stop_s=4.) for pid in source.particle_id)
        rows = [(11, 3., plane.center_m, plane.normal, 0, 1, 1)]
        return ReplayPass(source, basis, controls, prefix, observation=Observation.from_crossings(source, (plane,), rows, ends, method="sample"))

    result = automatic(release(), replay, **(options | {"selections": [dict(plane="out", direction=1, crossing=1)]}))
    stage, = result["interfaces"]
    assert result["selected_ids"] == [11, 23] and stage["not_arrived_ids"] == (23,)
    assert stage["arrived"] == dict(count=1, weight=2.)
    assert stage["cumulative_fraction"] == stage["conditional_fraction"] == 2/7
    assert result["peak_times_s"] == [2.]
    del options["selections"]
    options["in_capture_region"] = lambda p: p[..., 0] < 0
    empty = capture_replay(release(), trace, **options)
    assert empty.trigger_s is empty.observation is None and calls == [None]
    assert not empty.occupancy_count.flags.writeable and not empty.candidate_times_s.flags.writeable
    first = trace(release(), controls=())
    grid = Snapshots(first.source, [1., 2.], [11, 23],
                             [[[0., 0., 0.], [np.nan]*3], [[1., 0., 0.]]*2], stops)
    first = replace(first, snapshots=grid)
    calls.clear()
    capture_replay(first.source, trace, preflight=first, **options)
    with pytest.raises(ValueError, match="(?i)motion"):
        capture_replay(first.source, trace, preflight=replace(first, basis=replace(basis, clock_phase="rf1")),
                       **options)
    assert not calls


def test_capture_scan_shares_preflight_keeps_ties_and_replays_distinct_controls():
    from msdesign.compute.ion_processor import capture_scan
    from msdesign.compute.replay import ReplayPass, ReplayBasis

    calls = []
    source = release()
    basis = ReplayBasis("clock", "gas-free", "fixed", None)
    prefix = ((11, State(1., [0.]*3, [0.]*3)),)
    ends = tuple(TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=5.) for pid in (11, 23))
    grid = Snapshots(source, [2., 3., 4.], [11, 23], np.ones((3, 2, 3)), ends)
    for bad in (np.inf, -np.inf):
        velocity = np.zeros_like(grid.position_m)
        velocity[1, 0, 0] = bad
        with pytest.raises(ValueError, match="(?i)finite"):
            Snapshots(source, grid.time_s, grid.particle_ids, grid.position_m, ends,
                      velocity_m_s=velocity, velocity_side="recorded")

    def trace(births, *, controls):
        assert births is source
        calls.append(controls[0].first_effect_s if controls else None)
        return ReplayPass(births, basis, controls, prefix, snapshots=grid)

    args = dict(basis=basis, instance="ip", placement=Placement(), candidate_times_s=grid.time_s,
                in_capture_region=lambda p: p[..., 0] > 0, required_prefix_keys=[(11, 1.)],
                position_atol_m=0., velocity_atol_m_s=0.)
    assert capture_scan(source, trace, windows_s=[], **args) == ()
    rows = capture_scan(source, trace, windows_s=[(2., 4.), (3., 4.), (1., 3.)], **args)
    assert calls == [None, 2., 3.]
    assert [r.control.trigger.available_s for r in rows] == [4., 4., 3.]
    assert rows[0].peak_times_s.tolist() == [2., 3., 4.]
    assert rows[1].peak_times_s.tolist() == [3., 4.]
    assert rows[0].selected_ids is rows[2].selected_ids
    assert rows[0].occupancy_weight is rows[1].occupancy_weight
    from msdesign.fields.drive import RFDrive
    prefix += ((23, State(2.5, [0.]*3, [0.]*3)),)
    args["required_prefix_keys"].append((23, 2.5))
    pre = trace(source, controls=())
    mask = np.array([[True, False], [False, True], [True, True]])
    args["in_capture_region"] = lambda p: mask
    timing = Timing(oscillator=("ip", "lp_primary"), phase_rad=0.)
    rows = capture_scan(source, trace, windows_s=[(2., 4.)], preflight=pre, minimum_fraction=.25,
                        timing=timing, rf=RFDrive(1, .25), latency_s=.1, **args)
    assert calls[-2:] == [None, 4.1] and [r.trigger_s for r in rows] == [2., 3., 4.]
    assert [r.selected_ids.tolist() for r in rows] == [[11], [23], [11, 23]]
    _, region = occupancy_trigger(grid, window_s=(2., 4.), capture_mask=mask)
    assert retained_ids(region, start_s=2., stop_s=4.).size == 0
    assert retained_ids(region, start_s=3., stop_s=4.).tolist() == [23]


def test_bath_masks_and_random_restart():
    ip = replace(two_pressure_design(), high_m=.10, low_m=.06)
    points = [[-.10, 0, 0], [0., 0, 0], [0., 0, .002], [1, 0, 0]]
    from msdesign.physics import ATOMIC_MASS_KG, Species
    from msdesign.physics.gas import Gas

    n = Species("N2", 28*ATOMIC_MASS_KG, 0)
    hp, lp = (Gas.ideal(n, p, 300) for p in (1, .2))
    bath = dual_pressure(high=(hp,), low=(lp,), edges_m=ip.pressure_edges_m, half_widths_m=(.003, .002),
                         query_min_m=[-.11, -.01, -.01], query_max_m=[.2, .01, .01])
    assert bath.sample((.059, .0025, 0.), 0).gases == (lp,)
    assert bath.sample((.061, 0., 0.), 0).vacuum
    a, b, edge, outside = (bath.sample(p, 0) for p in points)
    assert a.gases == (hp,) and b.gases == (lp,) and edge.vacuum and outside.status == "outside"
    random = particle_rng(100, 23, "collision", sample_group="A")
    assert random.random() == 0.6594797819220152
    random.random(5)
    state = random.bit_generator.state
    restored = particle_rng(100, 23, "collision", sample_group="A")
    restored.bit_generator.state = state
    np.testing.assert_array_equal(random.random(7), restored.random(7))
    assert particle_rng(100, 23, "source", sample_group="A").random() != 0.6594797819220152

    def draws(group, batch):
        return {int(i): particle_rng(100, i, "collision", sample_group=group).random() for i in batch}

    original = draws("A", release().particle_id)
    batch = particle_rngs(100, [23, 11], "collision", sample_group="A")
    assert [rng.random() for rng in batch] == [original[23], original[11]]
    assert original == draws("A", [23]) | draws("A", [11])
    assert original[23] != draws("B", [23])[23]
    with pytest.raises(ValueError, match="(?i)sample group"):
        particle_rng(100, 23, "collision", sample_group=" ")


def test_pose_and_common_prefix_counterexamples():
    point = [0.005, 0.002, 0.004]
    world = IP_COMPATIBLE_FRAME.position(point)
    np.testing.assert_allclose(world, [-0.004, 0.005, 0.0078], atol=1e-16)
    np.testing.assert_allclose(IP_COMPATIBLE_FRAME.local_position(world), point, atol=1e-16)
    end = ObservationPlane("end", world, normal=IP_COMPATIBLE_FRAME.vector([0, 1, 0]))
    assert check_connection(end, end, position_tolerance_m=0, angular_tolerance_rad=0) == (0, 0)
    offset = np.array([0., -.00201970489258953, .003])
    other = replace(end, center_m=world+offset)
    assert check_connection(end, other, offset_m=offset, position_tolerance_m=1e-15,
                            angular_tolerance_rad=0)[0] < 1e-15
    for wrong in (-offset, [0., 0., .003], [0., -.00201970489258953, 0.]):
        with pytest.raises(ValueError, match="(?i)displacement"):
            check_connection(end, other, offset_m=wrong, position_tolerance_m=1e-15, angular_tolerance_rad=0)
    tilted = replace(end, normal=(np.sqrt(.75), 0., -.5))
    with pytest.raises(ValueError, match="(?i)normal"):
        check_connection(end, tilted, position_tolerance_m=0, angular_tolerance_rad=1.02)
    with pytest.raises(ValueError, match="(?i)normal"):
        check_connection(end, replace(end, normal=(0, 0, 1)),
                         position_tolerance_m=0, angular_tolerance_rad=0)
    p = [(11, State(1, point, [0, 0, 1]))]
    ends = tuple(TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=4.) for pid in (11, 23))
    compare = PrefixCheck(release(), [(11, 1)], 0, 0).against(p, before_s=2, ends=ends)
    compare(p, ends=ends)
    lost = TrackEnd(11, StopReason.CONTACT, complete=True, stop_s=1.5, last=State(1.5, point, [0, 0, 1]))
    prior = PrefixCheck(release(), [(11, 1)], 0, 0).against(p, before_s=2, ends=(lost, ends[1]))
    with pytest.raises(ValueError, match="(?i)state mismatch"):
        prior(p, ends=(replace(lost, last=State(1.5, point, [0, 0, -1])), ends[1]))
    with pytest.raises(ValueError, match="(?i)common samples"):
        PrefixCheck(release(), [(11, 1), (11, 1.5)], 0, 0).against(p, before_s=2, ends=ends)
    with pytest.raises(ValueError, match="(?i)state mismatch"):
        compare([(11, State(1, point, [0, 0, -1]))], ends=ends)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        compare(p + p, ends=ends)
    for vector in (0, [np.inf] * 3):
        with pytest.raises(ValueError):
            State(1, vector, [0, 0, 1])


def test_joint_directed_apertures_and_time_order():
    planes = tuple(ObservationPlane.axial(name, 0, radius_m=.1) for name in ("rf_ip", "ip_mr"))
    selections = tuple(dict(plane=p.key, direction=1, crossing=1) for p in planes)

    def stages(clock, x=0, direction=1, complete=True, path=selections):
        events = [(11, 3, [0,0,0], [0,0,1], 0, 1, 1)]
        if planes[1].in_aperture([x,0,0]):
            events.append((11, clock, [x,0,0], [0,0,direction], 1, direction, 1))
        obs = Observation(planes, (-1, 1), *zip(*events),
                          (TrackEnd(11, StopReason.PLANE, complete=True),
                           TrackEnd(23, StopReason.DOMAIN_EXIT, complete=complete)), method="fixture", source=release())
        return ordered_arrivals(release(), obs, path)

    first, second = stages(4)
    assert first.population == first.entered == (2, 7.)
    assert first.not_arrived_ids == (23,) and not second.not_arrived_ids
    assert first.arrived == second.entered == second.arrived == (1, 2.)
    assert first.cumulative_fraction == second.cumulative_fraction == 2/7
    assert first.conditional_fraction == 2/7 and second.conditional_fraction == 1.
    missed = stages(4, x=.2)
    assert missed == stages(4, direction=-1)
    assert missed[1].not_arrived_ids == (11,)
    assert missed[1].conditional_fraction == missed[1].cumulative_fraction == 0.
    absent = stages(4, path=[dict(s, crossing=2) for s in selections])
    assert absent[1].conditional_fraction is None and absent[1].cumulative_fraction == 0.
    with pytest.raises(ValueError, match="(?i)unique crossing"):
        stages(4, path=selections*2)
    with pytest.raises(ValueError, match="(?i)crossing"):
        stages(4, path=[{"plane": "rf_ip", "direction": 1}])
    with pytest.raises(ValueError, match="(?i)reverse"):
        stages(2)
    with pytest.raises(ValueError, match="(?i)complete"):
        stages(3, complete=False)


def test_causal_return_after_retrospective_control_and_common_motion():
    from msdesign.assemblies.models.return_detection import return_control
    from msdesign.compute.replay import ReplayPass, ReplayBasis, replay
    from msdesign.fields.timing import Action, Control, Trigger

    source = release()
    basis = ReplayBasis("rf0", "gas-v1", "joint-v1", ("PCG64", "A", "seed7-collisions-v1"))
    plane = ObservationPlane.axial("gate", 0., instance="mr")
    ends = (TrackEnd(11, StopReason.CONTACT, complete=True, stop_s=1.5, loss=Loss.ABSORBED),
            TrackEnd(23, StopReason.DURATION, complete=True, stop_s=27.))
    keys = [(11, 1.), (23, 3.), (23, 23.)]
    position = [0., 0., 0.]
    calls = []

    def trace(original, *, controls):
        assert original is source
        calls.append(len(controls))
        rows = [(23, i+2., plane.center_m, plane.normal, 0, 1, i) for i in range(1, 21)] if controls else []
        obs = Observation.from_crossings(source, (plane,), rows, ends, method="event fixture")
        prefix = [(pid, State(t, position, [0., 0., 1.])) for pid, t in keys]
        return ReplayPass(source, basis, controls, prefix, observation=obs)

    check = PrefixCheck(source, keys, 0., 0.)
    preflight = trace(source, controls=())
    a = Control(Trigger("retrospective", 2., 4.),
                (Action(("ip", "quench"), 2., 1.99), Action(("ip", "push"), 2.5, 2.5)))
    intermediate = replay(trace, preflight, a, basis=basis, check=check)
    args = dict(reference_id=23, crossing=20, through_s=26., plane=plane, direction=1,
                channel=("mr", "gate"), latency_s=.25, delay_s=.5)
    b = return_control(intermediate.observation, **args)
    assert b.trigger == Trigger("causal", 22., 22.25) and b.first_effect_s == 22.75
    assert return_control(preflight.observation, **args) is None
    with pytest.raises(ValueError, match="(?i)cover return window"):
        return_control(preflight.observation, **(args | {"through_s": 28.}))
    with pytest.raises(ValueError, match="(?i)causal"):
        replace(b, actions=(Action(("mr", "gate"), 22., 22.75),))
    with pytest.raises(ValueError, match="(?i)motion"):
        replay(trace, intermediate, b, basis=replace(basis, random_stream=("PCG64", "B", "seed7")), check=check)
    with pytest.raises(ValueError, match="(?i)earlier"):
        replay(trace, intermediate, a, basis=basis, check=check)
    with pytest.raises(ValueError, match="(?i)common sampl"):
        replay(trace, intermediate, b, basis=basis, check=PrefixCheck(source, keys[:1], 0., 0.))
    assert replay(trace, intermediate, b, basis=basis, check=check).controls == (a, b)
    assert calls == [0, 1, 2]
    compare = check.against(intermediate.prefix, before_s=b.first_effect_s, ends=ends)
    with pytest.raises(ValueError, match="(?i)termination facts"):
        compare(intermediate.prefix, ends=(replace(ends[0], stop_s=1.51), ends[1]))
    with pytest.raises(ValueError, match="(?i)termination"):
        compare(intermediate.prefix, ends=(replace(ends[0], stop_s=None), ends[1]))


def test_ip_thermal_cylinder_matches_historical_noncentral_rows():
    from msdesign.components.ion_processor.source import thermal_cloud
    from msdesign.particles.sampling import sequence

    slots = [99, 1]
    cloud = thermal_cloud(ion(524, 1), [100, 2], sequence(slots, 6, method="halton"),
                          center_m=(.001, 0, 0), radius_m=.001, length_m=.005,
                          mean_energy_j=5*ELEMENTARY_CHARGE_C, sigma_energy_j=ELEMENTARY_CHARGE_C,
                          transverse_k=300., time_s=3e-7)
    assert cloud.state_kind == "cloud" and np.all(cloud.time_s == 3e-7)
    np.testing.assert_allclose(cloud.position_m, [
        [.00342, .0007754407071716716, .00041488457390110087],
        [-.0005, -.00035355339059327365, .0006123724356957947]], rtol=1e-13)
    np.testing.assert_allclose(cloud.velocity_m_s, [
        [1207.2959506218265, -99.62227091405394, 27.856941926065222],
        [1203.4014598062458, -92.11941225928905, -98.39091812016076]], rtol=1e-13)
    with pytest.raises(ValueError, match="(?i)snapshot"):
        replace(cloud, time_s=[0, 1])
