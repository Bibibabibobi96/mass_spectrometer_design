from dataclasses import replace

import numpy as np
import pytest

from msdesign.analysis.optics.rays import drift, linear_limits, thin_lens
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.electrostatic_lens.focusing import collimate, ideal_tube, image_voltages
from msdesign.components.electrostatic_lens.electrodes import Ring, RoundLens, Tube
from msdesign.components.electrostatic_lens.paraxial import AxisPotential, aperture_power_per_m, paraxial
from msdesign.fields.cylindrical import SteppedTube
from msdesign.fields.samples import FieldSample, FieldStatus
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.geometry.solids import Revolve
from msdesign.particles.release import ParticleRelease
from msdesign.physics.species import ion
from msdesign.tracing import trace_field


def _lens():
    return RoundLens(tuple(Ring.tube(name, group, bore_m=.002, outer_m=.004, start_m=a, stop_m=b)
                           for name, group, a, b in (("left", "outer", -.01, -.0022),
                                                     ("middle", "bias", -.0018, .0018),
                                                     ("right", "outer", .0022, .01))))


def test_physical_gaps_wiring_and_ideal_wall_are_independent():
    lens = _lens()
    pair = Assembly((Mount("A", lens), Mount("B", lens, Placement(translation_m=(0., 0., .03)))))
    assert len(pair.wiring().inputs) == 4
    layout = pair.layout("doublet", planes=True)
    assert len(layout.electrode_geometry.members) == 6 and len(layout.planes) == 4
    assert layout.containing((.003, 0, .03)) == (("B", "middle"),)
    assert layout.containing((.001, 0, 0)) == ()
    assert pair.refinements("A", divisions=4, fringe_m=.001)[0].target.spacing_m[0] == pytest.approx(.0001)
    with pytest.raises(ValueError):
        RoundLens(lens.rings[::-1])
    taper = Ring("taper", "outer", ((-.01, .002, .004), (-.003, .003, .004)))
    assert isinstance(taper.electrode.body.shape, Revolve)
    with pytest.raises(ValueError, match="equal"):
        ideal_tube(replace(lens, rings=(taper, *lens.rings[1:])), edges_m=(-.002, .002),
                   group_v={"outer": 0, "bias": 1})


def test_named_ring_scan_follows_tapered_bore_and_rejects_removed_ring():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate
    from msdesign.assemblies.measurements import sites

    lens = _lens()
    straight = candidate(lens, None, Study(), "design.rings.right.bore_m", .003)[0]
    assert {r for _, r, _ in straight.positioned[-1].sections_m} == {.003}
    lens = RoundLens((*lens.rings[:-1], replace(lens.rings[-1], exit_bore_m=.002)))
    axis = "design.rings.right.exit_bore_m"
    for original in (lens, RoundLens(lens.rings[1:])):
        changed, _, _ = candidate(original, None, Study(), axis, .003)
        exit_site = sites(changed)["exit"]
        assert exit_site.radius_m == .003
        assert exit_site.frame == changed.frames["exit"]
        assert changed.measurement_sites["ring", "right"].radius_m == pytest.approx(.0025)
    with pytest.raises(ValueError, match="right"):
        candidate(RoundLens(lens.rings[:-1]), None, Study(), axis, .003)


def test_anchored_lens_keeps_wall_and_one_compensating_gap():
    from msdesign.application.conditions import Study
    from msdesign.application.studies import candidate

    tubes = tuple(Tube(k, k, .002, .003, wall_m=.001) for k in ("a", "b", "c"))
    lens = RoundLens(tubes, (.001, None), "b", "center", .012)
    changed = candidate(lens, None, Study(), "design.rings.a.bore_m", .0024)[0]
    assert changed.positioned[0].sections_m[1][2] == pytest.approx(.0034)
    long = candidate(lens, None, Study(), "design.rings.a.length_m", .004)[0]
    assert long.measurement_sites["ring", "b"].frame.translation_m[2] == pytest.approx(0)
    a, b, c = long.positioned
    assert c.sections_m[0][0]-b.sections_m[-1][0] == pytest.approx(.001)
    assert c.sections_m[-1][0]-a.sections_m[0][0] == pytest.approx(.012)
    with pytest.raises(ValueError):
        replace(tubes[0], outer_m=.004)


def test_hole_and_immersion_energy_and_signed_cardinal_points():
    p = ion(100, 1)
    energy = 100*p.charge_c
    assert aperture_power_per_m(p, energy_j=energy, before_v_m=500, after_v_m=100) == -1.
    z = np.linspace(0, .03, 17)
    assert paraxial(AxisPotential(z, z*0), p, entrance_energy_j=energy) == drift(.03)
    # Uniform acceleration changes longitudinal momentum, transverse velocity stays constant.
    m = paraxial(AxisPotential(z, -1e4*z), p, entrance_energy_j=energy)
    np.testing.assert_allclose(m.matrix, [[1., .02], [0., .5]], atol=1e-10)
    assert m.determinant == pytest.approx(.5)
    lens = drift(.01).then(thin_lens(50.)).then(drift(.03))
    assert lens.cardinal == pytest.approx((.02, .02, .01, -.03))
    assert lens.image(object_distance_m=None).distance_m == pytest.approx(-.01)
    assert lens.image(object_distance_m=.03) == pytest.approx((.01, -1.))
    assert thin_lens(50.).image(object_distance_m=.02).distance_m is None
    with pytest.raises(ValueError, match="Turning"):
        paraxial(AxisPotential([0, 1], [0, 0], [-500, 500]), p, entrance_energy_j=energy)


def test_picht_matches_independent_quadratic_vacuum_motion_including_endpoint_fields():
    # Phi = a (z^2 - r^2/2). Axial harmonic motion, transverse hyperbolic motion.
    p, a, length = ion(40, 1), 4e5, .012
    k = 100*p.charge_c
    omega = np.sqrt(2*a*p.charge_c/p.mass_kg)
    v = np.sqrt(2*k/p.mass_kg)
    t = np.arcsin(length*omega/v)/omega
    w, out = omega/np.sqrt(2), v*np.cos(omega*t)
    z = np.array([0., length])
    m = paraxial(AxisPotential(z, a*z*z, -2*a*z), p, entrance_energy_j=k)
    c, s = np.cosh(w*t), np.sinh(w*t)
    np.testing.assert_allclose(m.matrix, [[c, v*s/w], [w*s/out, v*c/out]], rtol=2e-10)

    class Saddle:
        breaks_s = ()

        def sample(self, position_m, time_s):
            return FieldSample(FieldStatus.VALID, a*np.multiply(position_m, [1., 1., -2.]))

    # A finite offset and a finite input tilt, keeping axial kinetic energy fixed.
    initial = np.array([[.0002, .003], [-.0003, -.002]])
    source = ParticleRelease(p, [4, 8], [1, 1], [0, 0],
                             [[x, 0, 0] for x in initial[:, 0]], [[v*u, 0, v] for u in initial[:, 1]])
    end = ObservationPlane.axial("out", length)
    obs = trace_field(source, Saddle(), planes=(end,), stop_on=(end, 1),
                      duration_s=t*1.1, max_step_s=t/8).observation
    order = obs.event_rows_in_birth_order()
    vel = obs.velocity_m_s[order]
    np.testing.assert_allclose(obs.time_s, t, rtol=1e-10)
    np.testing.assert_allclose(np.column_stack((obs.position_m[order, 0], vel[:, 0]/vel[:, 2])),
                               m.apply(initial), rtol=2e-9)


def test_multiple_wall_steps_are_linear_and_equal_neighbors_disappear():
    axis = np.linspace(-.003, .003, 17)
    z1, z2, z3 = -.002, 0., .002
    stack = SteppedTube(.002, (z1, z2, z3), (3., -2., -2., 5.))
    first, last = (SteppedTube(.002, (edge,), (0., 1.)) for edge in (z1, z3))
    expected = -5*np.array(first.axis(axis))+7*np.array(last.axis(axis))
    expected[0] += 3.
    np.testing.assert_allclose(stack.axis(axis), expected, atol=1e-9)
    single = RoundLens((_lens().rings[0],))
    v, e = ideal_tube(single, edges_m=(), group_v={"outer": 8.}).axis(axis)
    assert np.all(v == 8.) and np.all(e == 0.)


def test_wall_step_mirror_symmetry_laplace_and_einzel_voltage_branches():
    h = .002
    step = SteppedTube(h, (0.,), (0., 1.))
    assert step.sample((h, 0, 0), 0).status == FieldStatus.OUTSIDE
    assert step.axis(0.)[0] == pytest.approx(.5)
    # Interior field versus independent symmetric differences in all directions.
    point = np.array([.0008, -.0004, .0003])
    delta = 2e-7
    pts = np.vstack((point, point + delta*np.eye(3), point - delta*np.eye(3)))
    v, e = step.reference(pts)
    np.testing.assert_allclose((v[4:]-v[1:4])/(2*delta), e[0], rtol=1e-7)
    assert abs(np.trace(e[1:4]-e[4:])) < 1e-8
    unit = ideal_tube(_lens(), edges_m=(-h, h), group_v={"outer": 0, "bias": 1})
    z = np.linspace(-.012, .012, 81)
    response = AxisPotential(z, *unit.axis(z))
    np.testing.assert_allclose(response.electric_v_m, -response.electric_v_m[::-1], atol=2e-12)
    base, p = AxisPotential(z, z*0), ion(100, 1)
    k = 100*p.charge_c
    fits = image_voltages(base, response, p, entrance_energy_j=k, object_distance_m=None,
                          image_distance_m=.02, brackets_v=((-150, -30), (10, 70), (90, 200), (75, 85)),
                          tolerance_v=1e-9, residual_tolerance=1e-9)
    assert [r.status for r in fits] == ["resolved", "resolved", "turning", "unbracketed"]
    fine_z = np.linspace(-.012, .012, 161)
    fine = AxisPotential(fine_z, *unit.axis(fine_z))
    for fit in fits[:2]:
        m = paraxial(base.shifted(response, fit.voltage_v), p, entrance_energy_j=k)
        assert m.determinant == pytest.approx(1.)
        assert m.image(object_distance_m=None).distance_m == pytest.approx(.02, abs=1e-8)
        check = paraxial(AxisPotential(fine_z, fine.potential_v*fit.voltage_v,
                                      fine.electric_v_m*fit.voltage_v), p, entrance_energy_j=k)
        assert abs(check.image(object_distance_m=None).distance_m-.02) < 5e-7
    immersion = paraxial(AxisPotential(z, *SteppedTube(h, (0.,), (0., -100.)).axis(z)),
                          p, entrance_energy_j=k)
    assert immersion.determinant == pytest.approx(1/np.sqrt(2), rel=5e-7)
    fit = collimate(base, response, p, [[.0001, .003], [-.0001, -.003]], weights=[1, 2],
                    entrance_energy_j=k, interval_v=(0, 70), tolerance_v=1e-4)
    assert fit.status == "interior" and fit.residual < 1e-8


def test_weighted_waist_and_angular_minimum_have_different_controls():
    x, u, w = [-2., 0., 1.], [2., 0., 0.], [1, 2, 1]
    result = linear_limits(x, u, weights=w)
    assert result.waist_m > 0 and result.collimating_power_per_m < 0
    for target, step, offset, change, limit in (
            (result.waist_m, .1, x, u, result.minimum_width_m),
            (result.collimating_power_per_m, .1, u, np.negative(x), result.minimum_slope_sigma)):
        def width(d):
            y = np.array(offset)+d*np.array(change)
            return np.sqrt(np.average((y-np.average(y, weights=w))**2, weights=w))
        assert width(target) == pytest.approx(limit)
        assert width(target-step) > limit and width(target+step) > limit
    assert linear_limits(x, [0]*3, weights=w).waist_m is None
