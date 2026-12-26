"""Independent limits of routed RF guides."""

from dataclasses import replace
from math import atan, pi

import numpy as np
import pytest

from msdesign.components.multipole import AlongPath, Multipole, RodChange, Round, Segment, Taper
from msdesign.components.multipole.effective import depth_j, effective_energy_j, effective_force_n
from msdesign.components.multipole.matching import (
    bend_offset_m, bend_reference, compressed_energy_j, peak_for_depth_v, peak_for_q_v,
)
from msdesign.components.multipole.stability import mathieu_parameters
from msdesign.components.multipole.taper import tilted_rod_limit_m
from msdesign.components.multipole.transport import section_passage
from msdesign.fields.drive import RFDrive
from msdesign.fields.multipole import MultipoleField
from msdesign.geometry.centerline import Centerline
from msdesign.geometry.curves import Arc, Line, Path
from msdesign.geometry.electrodes import ElectrodeSet, require_axial_half_turn
from msdesign.geometry.placement import Placement
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing.contacts import ballistic_entries
from msdesign.tracing.motion import MotionOrigin, SampledTrack
from msdesign.tracing.terminal import TrackEnd


def test_inclined_rods_and_actual_end_cuts():
    guide = Multipole(4, .004, Round(.001), (Segment("", 0., .05),), route=Taper(.002))
    for choice in (guide, replace(guide, route=Taper(.002, .0005), angle_rad=.23)):
        rods = choice.electrodes
        require_axial_half_turn(ElectrodeSet.local("guide", rods), center_xy_m=(0., 0.))
        with pytest.raises(ValueError, match="half-turn"):
            altered = (*rods[:-1], replace(rods[-1], group="independent"))
            require_axial_half_turn(ElectrodeSet.local("guide", altered), center_xy_m=(0., 0.))
        with pytest.raises(ValueError, match="half-turn"):
            part = rods[-1].body
            pose = replace(part.placement, translation_m=(1.e-16, 0., 0.))
            shifted = replace(rods[-1], body=replace(part, placement=pose))
            require_axial_half_turn(ElectrodeSet.local("guide", (*rods[:-1], shifted)), center_xy_m=(0., 0.))
    line = guide.layout
    assert line.tilt_rad == pytest.approx(atan(-.04))
    assert line.rod_length_m == pytest.approx(np.hypot(.05, .002))
    assert line.min_gap_m(4)*1e3 == pytest.approx(.296478, abs=1e-6)
    assert tilted_rod_limit_m(4, aperture_m=.002, tilt_rad=line.tilt_rad,
                              gap_m=line.min_gap_m(4)) == pytest.approx(.001)
    with pytest.raises(ValueError, match="intersect"):
        replace(guide, sizing=Round(.00144))
    for end in (Taper(.002), Taper(.002, .0005), Taper(.006, .0014), Taper(.004)):
        g = replace(guide, route=end)
        b = g.electrodes[0].body
        for z in (1e-9, .025, .05-1e-9):
            section = g.layout.section(z)
            r = section.aperture_m
            assert b.contains((r+1e-9, 0., z))
            assert not b.contains((r-1e-9, 0., z))
            assert not b.contains((r+2*section.radial_m+1e-9, 0., z))
        assert not b.contains((end.exit_aperture_m+.0002, 0., .05+1e-9))
        assert g.planes[1].radius_m == end.exit_aperture_m


@pytest.mark.parametrize("exit_radius", [.002, .004, .006])
def test_conical_harmonic(exit_radius):
    field = MultipoleField(4, .004, 0., .05, RFDrive(75., 1e6, waveform="cosine"),
                           exit_radius_m=exit_radius)
    p = np.array([.0015, .0006, .024])
    e = field.electric_v_m(p, 0.)
    h = 1e-7
    species = ion(100, 1)
    def gradient(f):
        return np.array([(f(p+v)-f(p-v))/(2*h) for v in np.eye(3)*h])
    np.testing.assert_allclose(-gradient(lambda q: field.potential_v(q, 0.)), e, rtol=2e-8, atol=1e-6)
    assert abs(np.trace(gradient(lambda q: field.electric_v_m(q, 0.)))) < .1
    force = effective_force_n(field, species, p)
    np.testing.assert_allclose(-gradient(lambda q: effective_energy_j(field, species, q)),
                               force, rtol=5e-8, atol=1e-25)
    assert np.sign(force[2]) == np.sign(field.slope)
    edge = .5*(.004+exit_radius)
    assert field.potential_v((edge*(1-1e-10), 0., .025), 0.) == pytest.approx(75., rel=5e-10)
    with pytest.raises(ValueError):
        field.potential_v((edge, 0., .025), 0.)
    with pytest.raises(ValueError):
        field.potential_v((exit_radius+.00001, 0., .05), 0.)


def test_matching_and_bend_residual():
    species = ion(100, 1)
    k = dict(aperture_m=.004, frequency_hz=2e6)
    peak = peak_for_q_v(species, abs_q=.7, **k)
    assert mathieu_parameters(species, rf_peak_v=peak, dc_v=0., **k).q_x == pytest.approx(-.7)
    field = MultipoleField(3, .004, 0., .05, RFDrive(peak, 2e6))
    u = depth_j(field, species)
    assert peak_for_depth_v(species, order=3, energy_j=u, **k) == pytest.approx(peak)
    assert compressed_energy_j(u, entrance_m=.004, exit_m=.002)/u == pytest.approx(4.)
    assert bend_offset_m(field, species, axial_energy_j=100*u, bend_radius_m=.04) is None
    assert bend_offset_m(field, species, axial_energy_j=2.5*u, bend_radius_m=.04) == pytest.approx(.002)
    def residual(radius):
        def v(x, y):
            return bend_reference(x, y, order=3, aperture_m=1., bend_radius_m=radius)
        x, y, h = .35, .1, .0001
        assert v(1., 0.) == pytest.approx(1.)
        return ((v(x+h,y)+v(x-h,y)+v(x,y+h)+v(x,y-h)-4*v(x,y))/h**2
                +(v(x+h,y)-v(x-h,y))/(2*h*(radius+x)))
    assert residual(20.)/residual(40.) == pytest.approx(4., rel=.02)


def test_bend_frames_and_composite_smooth_transition():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate, parameters

    base = Multipole(4, .003, Round(.001), (Segment("", 0., .02),))
    bent = base.with_bend(.024, pi, inlet_m=.012, outlet_m=.014, gap_m=.001)
    assert len(bent.bodies) == 24
    assert bent.frames["exit"].translation_m == pytest.approx((-.024, -.014, 0.))
    assert bent.frames["exit"].rotation[:, 2] == pytest.approx(-bent.frames["entrance"].rotation[:, 2])
    assert bent.wiring("u").inputs == {("u", k) for k in ("rf", "inlet_common", "bend_common", "outlet_common")}
    wider = candidate(bent, None, Study(), "design.route.radius_m", .030)[0]
    assert wider.banks[1].stop_m-wider.banks[1].start_m == pytest.approx(.030*pi-.001)
    assert wider.banks[2].start_m-wider.banks[1].stop_m == pytest.approx(.001)
    assert wider.frames["exit"].translation_m == pytest.approx((-.030, -.014, 0.))
    assert wider.wiring("u") == bent.wiring("u")
    assert not any("segments" in k for k in parameters(wider, None, Study()))
    with pytest.raises(ValueError):
        bent.with_bend(.024, pi)
    with pytest.raises(ValueError):
        base.with_bend(.024, pi, inlet_m=.001, gap_m=.003)
    for arc, normal in ((pi/2, (-1, 0, 0)), (pi, (0, -1, 0))):
        route = AlongPath.circular(.01, arc)
        guide = Multipole(3, .001, Round(.0005), (Segment("", 0., route.line.length_m),), route=route)
        np.testing.assert_allclose(guide.planes[1].normal, normal, atol=1e-15)
        assert len(guide.electrodes) == 6 and len(guide.wiring("A").inputs) == 2
    leads = AlongPath.circular(.01, pi, inlet_m=.004, outlet_m=.008)
    continuous = replace(guide, route=leads, segments=(Segment("", 0., leads.line.length_m),))
    np.testing.assert_allclose(continuous.planes[1].center_m, (-.01, -.008, 0.), atol=1e-15)
    assert all(e.body.shape.operation == "union" for e in continuous.electrodes)
    line = Centerline(Path((Line((.01, -.01), (.01, 0.)), Arc((0., 0.), .01, 0., pi/2))))
    route = AlongPath(line, (1., 0., 0.), ((0., 0., 0.), (line.length_m, -.0002, .2)), 24)
    g = replace(guide, segments=(Segment("", 0., line.length_m),), route=route)
    assert g.planes[-1].radius_m == pytest.approx(.0008)
    for metal in g.electrodes:
        assert np.all(np.subtract(*metal.body.bounds_m) < 0.)


def test_adjustment_uses_segment_entrance_independently_of_solid_origin():
    c, s = np.cos(.001), np.sin(.001)
    delta = Placement(((c, -s, 0), (s, c, 0), (0, 0, 1)), (1e-5, 0., 0.))
    bend = AlongPath.circular(.006, pi, inlet_m=.0005, outlet_m=.0005)
    tilted = Multipole(4, .004, Round(.001), (Segment("", -.025, .025),), route=Taper(.002))
    curved = Multipole(4, .001, Round(.00036), (Segment("", 0., bend.line.length_m),), route=bend)
    for guide, base in ((tilted, (.004+.001*np.hypot(1., .04), 0., -.025)),
                        (curved, (.00736, -.0005, 0.))):
        edited = replace(guide, changes=(RodChange("rod_0", adjustment=delta),))
        before, after = (g.electrodes[0].body.placement for g in (guide, edited))
        points = np.array([base, np.add(base, (.0002, .0001, 0.))])
        np.testing.assert_allclose(after.position(before.local_position(points)),
                                   base+delta.position(points-base), rtol=0., atol=1e-17)
        assert guide.electrodes[1].body.placement == edited.electrodes[1].body.placement


def test_curved_material_selects_the_first_real_wall():
    route = AlongPath.circular(.01, pi)
    guide = Multipole(4, .001, Round(.00032), (Segment("", 0., route.line.length_m),), route=route)
    wall = guide.electrodes[0]
    assert wall.body.contains((0., .01132, 0.))
    assert not wall.body.contains((0., -.01132, 0.))
    geo = ElectrodeSet("arc", (("bend", wall),))
    src = ParticleRelease(ion(100, 1), [1, 2, 3], [1.]*3, [0.]*3,
                          [[0., -.02, z] for z in (0., .00032, .000319)],
                          [[0., 1., 0.]]*3)
    hit, tangent, grazing = ballistic_entries(src, geo, .04)
    assert hit[1] == ("bend", "rod_0") and hit[0] == pytest.approx(.031)
    assert tangent is None
    assert grazing[0] == pytest.approx(.03132-np.sqrt(.00032**2-.000319**2))


def test_installed_turn_exit_keeps_its_transport_axes_and_population():
    route = AlongPath.circular(.006, pi)
    guide = Multipole(4, .001, Round(.00036), (Segment("", 0., route.line.length_m),), route=route)
    pose = Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)), (.003, .002, .001))
    # The inlet shares the exit's supporting plane. A reverse pass is also outside this selection.
    p = pose.position([[-.0062, .001, -.0004], [.006, .001, 0.], [-.006, -.001, 0.]])
    v = pose.vector([[-100., -1000., 0.], [0., -1000., 0.], [0., 1000., 0.]])
    beam = ParticleRelease(ion(100, 1), [53, 17, 29], [1., 2., 1.], [0.]*3, p, v)
    origin = MotionOrigin(beam)
    tracks = [SampledTrack([0., 2e-6], [x, x+2e-6*u], [u, u],
                           TrackEnd(pid, "duration", complete=True, stop_s=2e-6), origin=origin)
              for pid, x, u in zip(beam.particle_id, p, v)]
    options = dict(station_m=guide.stop_m, placement=pose, instance="bend", name="exit")
    visit = section_passage(guide, beam, tracks, max_bracket_s=2e-6, **options)
    assert visit.arrivals.particle_id.tolist() == [53] and len(visit.arrivals.ends) == 3
    assert visit.coordinates[0, :5] == pytest.approx([.0003, .1, .0004, 0., 1e-6])
    assert visit.margin_m[0] == pytest.approx(.0005)
    with pytest.raises(ValueError, match="bracket"):
        section_passage(guide, beam, tracks, max_bracket_s=1e-6, **options)
