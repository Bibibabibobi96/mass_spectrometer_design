"""Independent references for multipole design, fields and finite conductors."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.components.multipole.design import (
    aperture_for_gap_m, gap_m, maximum_order, rod_limit_m,
)
from msdesign.components.multipole.layout import Segment, rod_body, transverse_gap_m
from msdesign.components.multipole.profiles import Ellipse, Equipotential, Round, equipotential_width
from msdesign.fields.drive import StaticDrive
from msdesign.fields.multipole import Harmonic, MultipoleField
from msdesign.analysis.fields.harmonics import Ring, angular_harmonics, interleaved_spectra
from msdesign.components.multipole import Multipole, RodChange, round_rods
from msdesign.components.multipole.quality import mode_ratios, planar_ratios
from msdesign.fields.planar import CircularSection
from msdesign.geometry.electrodes import ElectrodeSet, require_axial_half_turn
from msdesign.geometry.placement import Placement


@pytest.mark.parametrize("n", (2, 3, 4, 6, 11))
def test_regular_ring_and_cut(n):
    r, a = .002, .002/n
    segment = Segment("s", .001, .01)
    bodies = tuple(rod_body(n, i, .23, segment, r, Round(a)) for i in range(2*n))
    positions = np.array([b.placement.translation_m for b in bodies])
    assert np.array_equal(positions[:n, :2], -positions[n:, :2])
    np.testing.assert_allclose(np.linalg.norm(positions[:,:2], axis=1), r+a)
    gap = gap_m(n, r, a)
    np.testing.assert_allclose(np.linalg.norm(positions-np.roll(positions, 1, 0), axis=1), gap+2*a)
    assert rod_limit_m(n, r, gap_m=gap) == pytest.approx(a)
    assert aperture_for_gap_m(n, a, gap) == pytest.approx(r)
    assert transverse_gap_m(n, r, Ellipse(a, a)) == pytest.approx(gap)
    profile = Equipotential(.8*np.pi/(2*n), .006, 1e-8)
    edge = profile.contour(n, r).segments[0]
    u, v = edge.position_m(np.linspace(*edge.parameter_range, 1001)).T
    # The exact u at every v lies between the two displaced curves.
    lo, hi = [(((u+offset+1j*v)/r)**n).real for offset in (-1e-8, 1e-8)]
    assert np.max(lo) <= 1 <= np.min(hi)
    if n == 2:
        np.testing.assert_allclose(u, np.hypot(r, v), rtol=0., atol=1e-8)
    x, y = profile.front_m(n, r, 1e-5)
    assert y**2/(2*(x-r)) == pytest.approx(r/(n-1), rel=1e-5)
    assert equipotential_width(n, r, v[-1], back_m=.006, tolerance_m=1e-8).half_angle_rad == pytest.approx(profile.half_angle_rad)


def test_historical_bare_octupole_and_infeasible_changes():
    assert maximum_order(.002, .0006, minimum_gap_m=0.) == 6
    assert gap_m(4, .002, .0006) == pytest.approx(.0007899538483)
    assert gap_m(7, .002, .0006) < 0
    assert rod_limit_m(4, .002, gap_m=0., outer_radius_m=.003) == pytest.approx(.0005)
    with pytest.raises(ValueError):
        rod_limit_m(4, .002, gap_m=.002)
    with pytest.raises(ValueError):
        Multipole(2, .002, Equipotential(np.pi/4, .005, 1e-7), (Segment("", 0., .01),))
    with pytest.raises(ValueError):
        Multipole(3, .002, Equipotential(.24, .002, 1e-7), (Segment("", 0., .01),))


def test_mixed_field_uses_signed_quadrature_and_one_force():
    modes = (Harmonic(1, StaticDrive(-2.)), Harmonic(3, StaticDrive(4.)))
    field = MultipoleField(2, 1., 0., 1., StaticDrive(3.), angle_rad=np.pi/4, additional=modes)
    x, y, z = point = (.2, -.3, .5)
    assert field.potential_v(point, 0.) == pytest.approx(6*x*y-2*x+4*(x**3-3*x*y*y))
    expected = [2-6*y-12*(x*x-y*y), -6*x+24*x*y, 0.]
    np.testing.assert_allclose(field.electric_v_m(point, 0.), expected)
    np.testing.assert_allclose(field.sample(point, 0.).electric_v_m, expected)
    with pytest.raises(ValueError):
        field.unit_electric_per_m(point)
    for n in (3, 4, 11):
        single = replace(field, order=n, additional=())
        reverse = (-x, -y, z)
        assert single.potential_v(reverse, 0.) == pytest.approx((-1)**n*single.potential_v(point, 0.))
        np.testing.assert_allclose(single.electric_v_m(reverse, 0.), (-1)**(n+1)*single.electric_v_m(point, 0.))
        # Difference only the potentials, on axes distinct from the rotated field.
        xy = np.array([.63, -.32, z])
        h = 2.e-5
        plus, minus = [np.array([single.potential_v(xy+d, 0.) for d in sign*h*np.eye(3)])
                       for sign in (1, -1)]
        np.testing.assert_allclose((minus-plus)/(2*h), single.electric_v_m(xy, 0.), atol=2.e-8)
        assert abs(np.sum(plus+minus-2*single.potential_v(xy, 0.))/h**2) < 1.e-5


def test_segment_platforms_and_free_connections():
    sections = tuple(Segment(f"s{i}", .005*i, .005*i+.0046) for i in range(4))
    guide = Multipole(4, .002, Round(.0006), sections)
    assert len(guide.electrodes) == 32
    assert guide.circular_gap_m == pytest.approx(.0004)
    wire = guide.wiring("A")
    assert len(wire.inputs) == 5 and len(wire.rows) == 8
    values = {("A", f"s{i}_common"): StaticDrive(-i) for i in range(4)}
    settings = wire.bind(values | {("A", "rf"): StaticDrive(7.)})
    for i, e in enumerate(guide.electrodes):
        assert settings.voltages_v(0.)["A", e.group] == (-1)**i*7-i//8
    with pytest.raises(ValueError):
        guide.balanced_response("A")
    names = tuple(e.body.name for e in guide.electrodes)
    independent = replace(guide, connections=tuple(zip(names, names)))
    assert len(independent.wiring("A").inputs) == 32
    assert [e.body for e in independent.electrodes] == [e.body for e in guide.electrodes]
    with pytest.raises(ValueError):
        replace(guide, connections=independent.connections[:-1])
    with pytest.raises(ValueError):
        replace(guide, segments=(*sections, Segment("other", 0., .001)))
    staggered = replace(guide, segments=(Segment("front", 0., .01, (0, 2, 4, 6)),
                                       Segment("back", .001, .011, (1, 3, 5, 7))))
    assert len(staggered.electrodes) == 8 and len(staggered.wiring("A").rows) == 2


def test_scan_stays_on_named_bank_and_rod_after_reordering():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate

    sections = (Segment("front", 0., .01), Segment("back", .012, .02))
    edits = (RodChange("front_rod_1"), RodChange("back_rod_2"))
    for banks, changes in ((sections, edits), (sections[::-1], edits[::-1])):
        base = Multipole(2, .002, Round(.0006), banks, changes=changes)
        guide, _, _ = candidate(base, None, Study(), "design.segments.back.stop_m", .024)
        assert guide.frames["exit"].translation_m[2] == .024
        assert guide.measurement_sites["segment", "back"].frame.translation_m[2] == pytest.approx(.018)
        axis = "design.changes.front_rod_1.adjustment.translation_m[0]"
        shifted, _, _ = candidate(guide, None, Study(), axis, .0001)
        assert [b.name for a, b in zip(guide.bodies, shifted.bodies) if a != b] == ["front_rod_1"]


def test_local_change_breaks_half_turn_without_relabeling():
    q = round_rods(2, .002, .001, 0., .005)
    shifted = replace(q, changes=(RodChange("rod_1", adjustment=Placement(translation_m=(1e-5,0,0))),))
    def check(design):
        require_axial_half_turn(ElectrodeSet.local("Q", design.electrodes), center_xy_m=(0., 0.))
    check(q)
    assert q.electrodes[1].body.placement.translation_m[0] == 0.
    for item in (shifted, replace(q, order=3)):
        with pytest.raises(ValueError, match="wiring"):
            check(item)
    with pytest.raises(ValueError, match="intersect"):
        replace(q, changes=(RodChange("rod_1", adjustment=Placement(translation_m=(.003,-.003,0))),))
    assert q.electrodes[1].body.name == shifted.electrodes[1].body.name


def test_contour_datum_follows_physical_metal_and_disabled_scans():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate, parameters
    from msdesign.components.multipole import Contour
    from msdesign.geometry.curves import Arc, Line, Path

    path = Path.polygon((.001, -.0002), (.0013, -.0002), (.0013, .0002), (.001, .0002))
    guide = Multipole(2, .0018, path, (Segment("", 0., .01),))
    assert guide.planes[0].radius_m == pytest.approx(.001)
    assert not any("sizing" in k or "aperture_m" in k for k in parameters(guide, None, Study()))
    for mode, outer in (("translate", .0021), ("scale", .00234)):
        linked = replace(guide, sizing=Contour(path, mode, .001))
        assert linked.bodies[0].bounds_m[1][0] == pytest.approx(outer)
        moved = candidate(linked, None, Study(), "design.aperture_m", .002)[0]
        assert moved.planes[0].radius_m == pytest.approx(.002)
        assert moved.bodies[0].bounds_m[0][0] == pytest.approx(.002)
    arc = Arc((.002, 0.), .0004, 0., np.pi)
    free = Path((arc, Line(arc.position_m(1.), arc.position_m(0.))))
    assert replace(guide, sizing=free).planes[0].radius_m is None


def test_shielded_stack_keeps_independent_caps_and_single_ground():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate
    from msdesign.assemblies.designs.shielded_multipole.design import ShieldedMultipole
    from msdesign.components.multipole import SegmentStack

    banks = SegmentStack((("a", .01), ("b", .02)), (.001,), "b")
    guide = Multipole(4, .002, Round(.0006), banks)
    design = ShieldedMultipole(guide, .009, .0005, .001, .002, (.003, .0004), (.004, .0007))
    wire = design.assembly.wiring()
    assert wire.rows["shield", "ground"].gains == {}
    assert design.radial_gap_m == pytest.approx(.0013)
    spaced = candidate(guide, None, Study(), "design.segments.gaps_m.a%2Fb", .002)[0]
    assert spaced.banks[0].stop_m == pytest.approx(-.002)
    longer = candidate(design, None, Study(), "design.guide.segments.lengths_m.a.length_m", .012)[0]
    assert longer.guide.banks[1].start_m == guide.banks[1].start_m == 0.
    shell, a, b = longer.assembly.extract("shield").bodies
    assert a.bounds_m[0][2] == pytest.approx(-.0144)
    assert b == design.assembly.extract("shield").bodies[-1]
    assert shell.shape.base.length_m == pytest.approx(.036)
    with pytest.raises(ValueError, match="touches"):
        replace(design, inner_diameter_m=.006)


def test_part_dimensions_and_trims_follow_body_and_input_names():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate, parameters
    from msdesign.components.part.part import Part

    bodies = round_rods(2, .002, .0006, 0., .01).bodies
    for stock in (bodies, bodies[::-1]):
        part = Part(stock, group="bias", gains=(("bias", 1.), ("trim", -1.)))
        assert "design.gains.bias.gain" not in parameters(part, None, Study())
        moved = candidate(part, None, Study(), "design.bodies.rod_0.shape.radius_m", .0007)[0]
        assert [b.name for a, b in zip(stock, moved.bodies) if a != b] == ["rod_0"]


def test_replacement_sections_follow_the_array_and_retire_only_the_last_unused_size():
    q = round_rods(2, .002, .0005, 0., .005)
    cut = Equipotential(.35, .004, 1e-7)
    changes = tuple(RodChange(b.name, cut) for b in q.bodies)
    partial = replace(q, changes=changes[:-1])
    complete = replace(q, changes=changes)
    assert not partial.inactive_inputs() and complete.inactive_inputs() == {"sizing"}
    assert partial.bodies[-1] == q.bodies[-1]
    for guide in (complete, replace(complete, aperture_m=.0021)):
        path = guide.bodies[0].shape.profile
        assert all(b.shape.profile is path for b in guide.bodies)
        assert min(u for u, v in path.segments[0].control_points_m) == pytest.approx(guide.aperture_m)
    with pytest.raises(ValueError, match="positive branch"):
        replace(q, order=5, changes=changes)


def test_known_modes_noise_and_axial_counterexample():
    def measure(r, start, count, axial=False):
        ring = Ring((0., 0., 0.), r, count, start)
        x, y, z = ring.positions_m.T
        w = x+1j*y
        v = (w**4).imag + .003*(w**20).real
        if axial:
            v += (w**2).real*(z*z-r*r/6)
        return angular_harmonics(ring, v, max_order=20, time_s=0., condition="unit")
    rows = measure(.65, 0., 64), measure(.8, .031, 128)
    assert rows[0].direction_rad(4, noise_v=1e-10) == pytest.approx(np.pi/8)
    assert rows[0].direction_rad(1, noise_v=1e-10) is None
    args = dict(reference_m=1., noise_v=1e-12, coefficient_tolerance_v=1e-10)
    a, b = planar_ratios(rows, 4, **args)
    assert a.amplification[19] == pytest.approx(984.886748)
    assert a.amplitude_ratio[19] == pytest.approx(.003)
    assert b.amplitude_ratio[19] == pytest.approx(.003)
    # Each extreme agrees with the middle ring, but not with the other extreme.
    mid = measure(.7, 0., 64)
    lo, hi = replace(rows[0], mean_v=-7e-11), replace(rows[1], mean_v=7e-11)
    for rings in ((mid, lo, hi), (hi, mid, lo)):
        with pytest.raises(ValueError, match="Radial"):
            planar_ratios(rings, 4, **args)
    with pytest.raises(ValueError, match="Radial"):
        planar_ratios([measure(r, 0., 64, True) for r in (.65, .8)], 4, **args)
    with pytest.raises(ValueError, match="Target"):
        mode_ratios(rows[0], 3, noise_v=1e-10)
    with pytest.raises(ValueError, match="2K"):
        measure(.65, 0., 40)

    # A high mode aliases onto a resolved one, even reversing its apparent sign.
    ring = Ring((0., 0., .1), .75, 256)
    v = .1*np.cos(6*ring.angles_rad)+np.cos(58*ring.angles_rad)
    opts = dict(max_order=6, condition="static", time_s=0.)
    dense = angular_harmonics(ring, v, **opts)
    offsets = interleaved_spectra(ring, v, count=64, **opts)
    assert dense.cosine_v[5] == pytest.approx(.1)
    np.testing.assert_allclose([s.cosine_v[5] for s in offsets], [1.1, .1, -.9, .1])
    for i, s in enumerate(offsets):
        np.testing.assert_allclose(s.ring.positions_m, ring.positions_m[i::4], atol=1e-14)
    with pytest.raises(ValueError, match="divide"):
        interleaved_spectra(ring, v, count=63, **opts)


def test_planar_coax_and_round_rod_convergence():
    coax = CircularSection(((0., 0., .001),), (8.,), .004, -2.)
    v, e, err = coax.sample([[0., .002]], nodes=32, source_fraction=.5, residual_limit_v=1e-8)
    assert v[0] == pytest.approx(3.)
    np.testing.assert_allclose(e[0], [0., 10/(.002*np.log(4))], atol=1e-6)
    guide = round_rods(4, .004, .00144, 0., .01)
    problem = CircularSection.from_slice(guide.electrodes, dict(even=100., odd=-100.),
                                         z_m=.005, shield_m=.02, shield_v=0.)
    probes = Ring((0., 0., 0.), .0032, 64).positions_m[:,:2]
    with pytest.raises(ValueError, match="Unresolved"):
        problem.sample(probes, nodes=8, source_fraction=.5, residual_limit_v=1e-6)
    coarse, fine = [problem.sample(probes, nodes=k, source_fraction=f, residual_limit_v=.001)
                    for k, f in ((32, .52), (48, .54))]
    assert fine[2] < coarse[2] and np.linalg.norm(coarse[1]-fine[1], axis=1).max() < .01
    assert fine[0][0] == pytest.approx(-fine[0][8])
    with pytest.raises(ValueError, match="vacuum"):
        problem.sample([[.005, 0.]], nodes=8, source_fraction=.5, residual_limit_v=.001)


def test_finite_profiles_keep_one_identity_in_cad_and_native_projections():
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import placed_solids
    from msdesign.adapters.cadquery.queries import measure_solid
    from msdesign.adapters.cadquery.step import geometry_relations
    from msdesign.adapters.comsol.geometry import projection
    from msdesign.adapters.simion.geometry import native_gem

    segments = (Segment("", -.002, .002),)
    for guide in (Multipole(2, .001, Equipotential(.45, .0022, 1e-7), segments),
                  Multipole(3, .001, Ellipse(.0005, .0003), segments)):
        geo = ElectrodeSet.local("guide", guide.electrodes)
        solids = placed_solids(geo)
        overlaps, contacts, minimum = geometry_relations(solids, cross_instance_only=False)
        assert not overlaps and not contacts
        assert minimum[0] == pytest.approx(transverse_gap_m(guide.order, .001, guide.profile), abs=3e-7)
        cfg, _ = projection(geo, measurements={k: measure_solid(s) for k,s in solids.items()})
        projected = native_gem(geo, pitch_m=.000125, origin_m=(-.004,)*3, extent_m=(.008,)*3,
                                 surface="fractional", ideal_grids=(), deflection_m=1e-6)
        gem, groups = projected.gem, projected.groups
        assert len(solids) == cfg["bodies"] == 2*guide.order
        assert len(groups) == 2 and all(e.body.name in gem for e in guide.electrodes)


def test_finite_rod_contact_with_ellipse_and_controlled_front():
    from msdesign.geometry.curves import Path
    from msdesign.geometry.solids import Extrude
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    from msdesign.tracing.contacts import ballistic_entries
    rays = ParticleRelease(ion(100, 1), [1, 2], [1., 1.], [0., 0.],
                           [[0., .00015, 0.], [0., .00015, .005]], [[1000., 0., 0.]]*2)
    segments = (Segment("", -.002, .002),)
    for profile in (Ellipse(.0005, .0003), Equipotential(.45, .0022, 1e-8)):
        e = Multipole(2, .001, profile, segments).electrodes[0]
        if isinstance(e.body.shape, Extrude):
            solid = e.body.shape.convex_prism(deflection_m=1e-7)
            e = replace(e, body=replace(e.body, shape=solid))
            expected = np.hypot(.001, .00015)
        else:
            expected = .0015-.0005*np.sqrt(.75)
        hit, miss = ballistic_entries(rays, ElectrodeSet.local("guide", [e]), 4e-6)
        assert miss is None and hit[1] == ("guide", "rod_0")
        assert hit[2][0] == pytest.approx(expected, abs=1.2e-7 if type(profile) is Equipotential else 1e-15)
    concave = Path.polygon((0., 0.), (1., 0.), (.5, .5), (1., 1.), (0., 1.))
    with pytest.raises(ValueError, match="convex"):
        Extrude(concave, 1.).convex_prism(deflection_m=.01)
