import numpy as np
import pytest

from msdesign.analysis.beam.passage import transmission
from msdesign.analysis.beam.comparison import ray_passage, section_coordinates
from msdesign.analysis.motion.diagnostics import event_response, propagated_force
from msdesign.analysis.optics.rays import drift
from msdesign.analysis.sensitivity import fit_response, power_terms
from msdesign.analysis.optics.transfer import local_transfer, probe_offsets, probe_response, propagate
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.electrostatic_lens.aberrations import parallel_fan
from msdesign.components.electrostatic_lens.electrodes import Ring, RoundLens
from msdesign.components.electrostatic_lens.paraxial import AxisPotential, paraxial
from msdesign.components.multipole import round_rods
from msdesign.fields.electric import UniformField
from msdesign.fields.samples import FieldSample, FieldStatus
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles.release import ParticleRelease, reference_probes
from msdesign.physics.kinematics import kinetic_energy_j, speed_m_s
from msdesign.physics.quantities import Axis
from msdesign.physics.species import ion
from msdesign.tracing import trace_field
from msdesign.tracing.boundaries import electrode_walls


P = ion(100, 1)


def _screen(plane):
    return plane.key, Placement(translation_m=plane.center_m)


def test_directed_fan_identifies_drift_then_predicts_a_held_out_ray():
    v = 3000.
    energy = kinetic_energy_j(P, v)
    center = ParticleRelease(P, [53], [1.], [1e-6], [[0., 0., 0.]], [[0., 0., -v]])
    dx = np.vstack((probe_offsets([5e-6, .003, 1e-9, energy*.01]), [8e-7, -.002, 2e-10, 0.]))
    x, slope, t, k = dx.T
    z = x*0
    probes = reference_probes(center, cohort="reverse", particle_ids=np.arange(len(dx))+2**53,
                              offsets_m=np.c_[x, z, z], energy_changes_j=k, time_offsets_s=t,
                              directions=np.c_[slope, z, z-1])
    assert probes.role == "reference" and center.velocity_m_s[0, 0] == 0
    np.testing.assert_allclose(kinetic_energy_j(P, probes.velocity_m_s), energy+k, rtol=2e-15, atol=0.)
    plane = ObservationPlane.axial("exit", -.01)
    field = UniformField(FieldSample(FieldStatus.VALID, [0.]*3, [0.]*3))
    obs = trace_field(probes, field, duration_s=5e-6, max_step_s=20e-9, planes=(plane,)).observation
    selected = obs.select(plane=plane.key, direction=-1, crossing=1)
    coords = section_coordinates(selected, _screen(plane)[1], min_axial_speed_m_s=100.)
    y = coords[selected.event_rows_in_birth_order()][:, [0, 1, 4, 5]]
    np.testing.assert_allclose(y[:, 1], slope)
    axes = Axis("x", "m"), Axis("slope", "1"), Axis("time", "s"), Axis("energy", "J")
    settings = dx + [0., 0., 1e-6, energy]
    args = dict(measured=y[:-1], evidence=probes.particle_id[:-1], branches=[("exit", -1, 1)]*17)
    result = probe_response(axes, axes, settings=settings[:-1], **args)
    np.testing.assert_allclose(result.predict(dx[-1]).fine[:2], y[-1, :2], atol=1e-17)
    assert result.slopes.fine[2, 2] == pytest.approx(1.)
    assert result.slopes.fine[2, 3]*energy == pytest.approx(-.005/v, rel=2e-5)
    with pytest.raises(ValueError, match="axis"):
        probe_response((*axes[:3], Axis("time", "ns")), axes, settings=settings[:-1], **args)
    with pytest.raises(ValueError, match="evidence"):
        probe_response(axes, axes, settings=settings[:-1], **dict(args, evidence=[53]*17))
    settings[2, 3] = np.nextafter(energy, np.inf)
    with pytest.raises(ValueError, match="symmetric"):
        probe_response(axes, axes, settings=settings[:-1], **args)
    # At a large epoch the nominal half step rounds from 1.5 to 2 ulps.
    # Even the identity would then have a false fine slope of 4/3.
    clock = probe_offsets([3*np.spacing(1e6)]) + 1e6
    with pytest.raises(ValueError, match="symmetric"):
        probe_response(axes[2:3], axes[2:3], settings=clock, measured=clock,
                       evidence=range(5), branches=["clock"]*5)


def test_partial_local_optics_rejects_lost_clock_and_unseen_directions():
    options = dict(input_scales=[1e-3, 1e-9], state_scales=[1e-3, 1e-3],
                   rank_tolerance=1e-10, output_atol=[1e-12])
    # Incident observations only constrain the diagonal x=y.
    observed = [[1., 0.], [1., 0.]]
    hidden = local_transfer(observed, [[2., 1e6]], **options)
    assert not hidden.consistent and hidden.matrix is None
    partial = local_transfer(observed, [[2., 0.]], **options)
    assert partial.consistent and partial.matrix is None
    assert partial.apply([.001, .001], span_atol=1e-14) == pytest.approx([.002])
    with pytest.raises(ValueError, match="span"):
        partial.apply([.001, 0.], span_atol=1e-14)
    full = local_transfer([[1., 0.], [0., 1e6]], [[2., 1e6]], **options)
    np.testing.assert_allclose(full.matrix, [[2., 1.]])


def test_moving_event_switch_and_direct_force_are_distinct():
    # A surface moves 3 mm while the ion moves 1 mm at a common clock.
    crossing = event_response([[.001], [0.]], [2., 0.], event_change=[-.002], event_rate=2.)
    np.testing.assert_allclose(crossing.at_event[:, 0], [.003, 0.])
    np.testing.assert_allclose(crossing.after_switch([2., 4.])[:, 0], [.001, -.004])
    turn = event_response([[.002], [.01]], [0., -10.], event_change=[.01], event_rate=-10.)
    np.testing.assert_allclose(turn.at_event[:, 0], [.002, 0.])
    with pytest.raises(ArithmeticError):
        event_response([[1.]], [0.], event_change=[1.], event_rate=1e-9, rate_error=1e-8)
    t = np.linspace(0., 2., 9)
    kernel = np.zeros((len(t), 1, 3))
    kernel[:, 0, 0] = 2.-t
    f = np.tile([4., 0., 0.], (len(t), 1))
    assert propagated_force(t, f, kernel, mass_kg=2., max_gap_s=.25)[-1, 0] == pytest.approx(4.)
    effects = propagate([drift(1.).matrix, [[1., 1.]]], [1., 2.], [[0., -1.], [.25]])
    np.testing.assert_allclose(effects[:, 0], [5., -1., .25])


def test_cubic_cancellation_does_not_certify_an_achromat():
    x = probe_offsets([1.])
    axes = (Axis("energy_per_charge", "V"),)
    result = probe_response(axes, (Axis("period", "s"),), settings=x, measured=x**3-x,
                            evidence=range(5), branches=["return"]*5)
    assert result.slopes.coarse[0, 0] == 0
    np.testing.assert_allclose(result.slopes.odd_terms(result.steps), [[[-1.]], [[1.]]])
    np.testing.assert_allclose(result.slope_errors([[0.], [.1], [.3], [.2], [.2]]), [[[.2]], [[.4]]])
    with pytest.raises(ValueError, match="symmetric"):
        probe_response(axes, axes, settings=[[0.], [-1.], [1.], [-1.], [1.]], measured=x,
                       evidence=range(5), branches=["return"]*5)
    with pytest.raises(ValueError, match="distinct"):
        power_terms(x, [(1,), (1,)])
    with pytest.raises(ValueError):
        power_terms(x, [(-1,)])


def test_width_and_shift_have_distinct_responses_to_one_shared_control():
    from msdesign.analysis.search import local_correction
    points = np.array([[x, y] for x in (-1., 0., 1.) for y in (-2., 0., 2.)] + [[.25, -.3]])
    x, y = points.T
    terms = power_terms(points, [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1)])
    signals = np.c_[2+x*x+3*x*y, 4*y-x]
    fit = fit_response(terms[:-1], signals[:-1], weights=np.ones(len(x)-1))
    np.testing.assert_allclose(fit.coefficients[:, 3:], [[1., 3.], [0., 0.]], atol=1e-14)
    np.testing.assert_allclose(fit.coefficients @ terms[-1], signals[-1])
    # A common offset can align the mean of two arrivals, never their separation.
    _, rs = local_correction([[1.], [1.]], [3., 1.], output_scales=[1., 1.],
                             scales=[1.], lower=[-5.], upper=[5.], rank_tolerance=1e-8)
    np.testing.assert_allclose(rs, [1., -1.])


def test_new_supply_can_extend_range_without_adding_a_direction():
    from msdesign.analysis.search import local_correction
    r = [1e-6, 2e-10]
    def correct(response):
        return local_correction(response, r, output_scales=[1e-6, 1e-10], lower=[-.5, -.5],
                                upper=[.5, .5], scales=[1., 1.], rank_tolerance=1e-9)
    fit, remainder = correct([[1e-6, 2e-6], [2e-10, 4e-10]])
    assert fit.rank == 1 and fit.free == 2 and fit.bounded_norm < 1e-13
    np.testing.assert_allclose(remainder, [0., 0.], atol=1e-20)
    independent, _ = correct([[1e-6, 1e-6], [2e-10, -1e-10]])
    assert independent.rank == 2 and independent.bounded_norm > 0


def test_off_channel_doublet_tail_is_outside_the_rod_and_the_model():
    # Recorded ID 11 at the high-z entrance of the second lens of a reverse-going beam.
    q = round_rods(2, .0014, .0002, -.0315, -.0285)
    mount = Mount("Q2", q, Placement(translation_m=(0., -.055, 0.)))
    layout = Assembly((mount,)).layout("doublet", planes=True)
    point = np.array([-.0586, -53.1162, -28.5])*.001
    assert not layout.planes[-1].in_aperture(point)
    assert layout.containing(point) == ()
    assert layout.containing([0., -.0534, -.03]) == (("Q2", "rod_1"),)


def test_combined_guide_and_lens_keep_bypass_contact_and_geometric_acceptance_separate():
    # Historical dimensions. Zero-field control, deliberately add a ray outside the entire assembly.
    q = round_rods(2, .001, .0005, -.0025, -.0005)
    lens = RoundLens(tuple(Ring.tube(name, group, bore_m=.00075, outer_m=.002, start_m=z, stop_m=z+.0005)
                           for name, group, z in (("i", "g", .0005), ("b", "v", .0015), ("o", "g", .0025))))
    src = ParticleRelease(P, [17, 29, 53, 61], [1, 2, 4, 1], np.zeros(4),
                          np.array([[0, 0, -3], [.25, .125, -3], [.875, 0, -3], [2.25, 0, -3]])*.001,
                          [[0, 0, 3000]]*4)
    start, end = ObservationPlane.axial("start", -.00275), ObservationPlane.axial("end", .0035)

    def simulate(dx):
        assembly = Assembly((Mount("Q", q), Mount("L", lens, Placement(translation_m=(dx, 0, 0)))))
        layout = assembly.layout("Q-L", planes=True)
        return trace_field(src, UniformField(FieldSample(FieldStatus.VALID, (0, 0, 0))),
                           planes=(start, *layout.planes, end), stop_on=(end, 1),
                           boundaries=electrode_walls(layout.electrode_geometry, action="stop"),
                           duration_s=3e-6, max_step_s=3e-7).observation

    obs = simulate(0.)
    assert obs.end_for(53).boundary.target == ("L", "i")
    assert obs.end_for(61).boundary is None
    assert transmission(src, obs.select(plane=("L", "exit"), direction=1)) == 3/8
    assert transmission(src, obs.select(plane=end, direction=1)) == 4/8
    rays = ray_passage(obs, entrance=_screen(start), exit=_screen(end), min_axial_speed_m_s=0.)
    assert rays.members.common_ids.tolist() == [17, 29, 61]
    assert rays.members.only_left_ids.tolist() == [53]
    model = drift(.00225).then(drift(.004))
    np.testing.assert_allclose(rays.residuals(x_map=model, y_map=model), 0., atol=1e-16)
    with pytest.raises(ValueError, match="truncated"):
        parallel_fan(rays, axis="x", reference_energy_j=1e-18, slope_atol=0., transverse_atol_m=0.)
    with pytest.raises(ValueError, match="grazing"):
        ray_passage(obs, entrance=_screen(start), exit=_screen(end), min_axial_speed_m_s=3000.)
    with pytest.raises(ValueError, match="frame"):
        ray_passage(obs, entrance=(start.key, Placement()), exit=_screen(end), min_axial_speed_m_s=0.)
    shifted = simulate(.0002)
    assert transmission(src, shifted.select(plane=("L", "exit"), direction=1)) == 7/8
    assert shifted.end_for(53).boundary is None


def test_accepted_slopes_and_pullback_do_not_require_a_square_map():
    from msdesign.analysis.optics.rays import double_aperture
    from msdesign.analysis.optics.transfer import pullback

    a, b, length = .001, .002, .1
    assert double_aperture(a, b, separation_m=length, shape="slit") == pytest.approx(8e-5)
    assert double_aperture(a, b, separation_m=length, shape="disk") == pytest.approx(
        np.pi**2*a**2*b**2/length**2, abs=1e-22)
    matrix = [[1., length, 0.]]
    rays = [[0., 0., 1.], [a, .02, 2.], [a, .02, 4.]]
    stages = [pullback(matrix, offset=[0], center=[c], normalizer=[[1/b]]) for c in (0., .003)]
    assert (stages[0].score(rays) <= 1).tolist() == [True, False, False]
    assert (stages[1].score(rays) <= 1).tolist() == [False, True, True]


def test_ellipse_shape_offset_and_area_separate_from_canonical_coupling():
    from msdesign.analysis.optics.phase_space import eigenemittances, ellipse_match

    ref = np.diag([1e-6, 1e-4])
    match = ellipse_match([.002, 0.], ref*4., target_mean=[0.,0.], target_covariance=ref)
    assert match == pytest.approx((4., 4., 1.))
    changed = ellipse_match([0.,0.], np.diag([4e-6, 2.5e-5]), target_mean=[0.,0.], target_covariance=ref)
    assert changed == pytest.approx((0., 1., 2.125))
    sigma = np.diag([1e-6, 1e-48, 9e-6, 1e-48])
    mix = np.kron([[1., 1.], [-1., 1.]], np.eye(2))/np.sqrt(2)
    coupled = mix @ sigma @ mix.T
    assert coupled[0, 0] != sigma[0, 0]
    for cov in (sigma, coupled):
        np.testing.assert_allclose(eigenemittances(canonical_covariance=cov), [1e-27, 3e-27], rtol=1e-12)
    with pytest.raises(ValueError):
        eigenemittances(canonical_covariance=np.ones((4, 4)))


def test_joint_hard_requirements_can_be_met_when_least_squares_violates_one():
    from msdesign.analysis.search import joint_limits, local_correction

    # |x| <= 1, |2(x-1.4)| <= 1, in different physical units.
    a, r = [[1e-3], [2e-9]], [0., -2.8e-9]
    controls = dict(lower=[0.], upper=[2.], scales=[.2])
    fit, _ = local_correction(a, r, output_scales=[1e-3, 1e-9], rank_tolerance=1e-10, **controls)
    assert fit.step == pytest.approx((1.12,))
    units = [1e-3, 1e-9]*2
    needs = dict(values=r*2, directions=["min"]*2+["max"]*2, limits=[-1e-3, -1e-9, 1e-3, 1e-9],
                 output_scales=units)
    result = joint_limits(a*2, **controls, **needs)
    assert result.feasible and min(result.margins) > 0 and result.step == pytest.approx([2.8/3])
    blocked = joint_limits(a*2, **dict(controls, upper=[.8]), **needs)
    assert not blocked.feasible and blocked.at_upper == (0,) and blocked.worst_violation == pytest.approx(.2)
    fixed = joint_limits(np.tile(a*2, (1, 2)), lower=[-1.,-1.], upper=[1.,1.], scales=[1.,.1],
                         preserve=[[1.,1.]], **needs)
    assert fixed.feasible is False and fixed.worst_violation == pytest.approx(1.8)

    # A scaled upper stop must still be the original stop, including when 0.1/11*11 > 0.1.
    box = dict(lower=[0.], upper=[.1], scales=[11.])
    fit, _ = local_correction([[1]], [-.2], output_scales=[1.], rank_tolerance=1e-10, **box)
    edge = joint_limits([[1]], [0.], directions=["min"], limits=[.1], output_scales=[.1], **box)
    assert fit.step == edge.step == (.1,) and edge.margins == (0.,) and edge.at_upper == (0,)
    tiny = joint_limits([[1]], [1e6], directions=["max"], limits=[1e6], output_scales=[1.],
                        lower=[1e-12], upper=[2e-12], scales=[1e-12])
    assert tiny.predicted == (1e6,) and tiny.margins[0] < 0 and tiny.feasible is not True


def test_returning_probe_cannot_supply_a_single_pass_fit():
    start, end = ObservationPlane.axial("start", .0002), ObservationPlane.axial("end", .0008)
    source = ParticleRelease(P, [7], [1.], [0.], [[0., 0., 0.]], [[0., 0., 2000.]])
    field = UniformField(FieldSample(FieldStatus.VALID, [0., 0., -2e9*P.mass_kg/P.charge_c]))
    obs = trace_field(source, field, planes=(start, end), duration_s=2e-6, max_step_s=3e-7).observation
    with pytest.raises(ValueError, match="repeated"):
        ray_passage(obs, entrance=_screen(start), exit=_screen(end), min_axial_speed_m_s=0.)


def test_symmetric_cubic_vacuum_fan_converges_to_independent_paraxial_derivatives():
    # Phi = a (z^3 - 1.5 z r^2). At z=0 the plane is equipotential for all heights.
    a, length, k = 4e7, .01, 100*P.charge_c
    start, end = ObservationPlane.axial("start", 0.), ObservationPlane.axial("end", length)

    class Cubic:
        breaks_s = ()

        def sample(self, position_m, time_s):
            x, y, z = position_m
            return FieldSample(FieldStatus.VALID, 3*a*np.array([x*z, y*z, .5*(x*x+y*y)-z*z]))

    def scan(scale):
        h = np.tile(np.arange(-2, 3), 3)*.0004*scale
        v = speed_m_s(P, k)*np.sqrt(1+np.repeat([-.005, 0., .005], 5)*scale)
        zeros = np.zeros(15)
        src = ParticleRelease(P, np.arange(15, 0, -1), zeros+1, zeros, np.column_stack((h, zeros, zeros-1e-8)),
                              np.column_stack((zeros, zeros, v)), role="reference")
        obs = trace_field(src, Cubic(), planes=(start, end), stop_on=(end, 1),
                          duration_s=2e-6, max_step_s=2e-7).observation
        rays = ray_passage(obs, entrance=_screen(start), exit=_screen(end), min_axial_speed_m_s=10.)
        assert rays.members.common_ids.tolist() == src.particle_id.tolist()
        return parallel_fan(rays, axis="x", reference_energy_j=k, slope_atol=1e-11, transverse_atol_m=0.)

    axis = AxisPotential([0., length], [0., a*length**3], [0., -3*a*length**2])

    def height_response(d):
        return paraxial(axis, P, entrance_energy_j=k*(1+d)).a

    coarse, fine = scan(1.), scan(.5)
    linear, cubic, chromatic = fine.coefficients[0, [1, 3, 5]]
    assert linear == pytest.approx(height_response(0.), rel=1e-6)
    assert chromatic == pytest.approx((height_response(1e-5)-height_response(-1e-5))/2e-5, rel=.002)
    assert cubic < 0 and cubic == pytest.approx(coarse.coefficients[0, 3], rel=.005)
    assert fine.coefficients[1, 2] < 0
    assert np.all(abs(fine.residuals).max(axis=0) < .25*abs(coarse.residuals).max(axis=0))
    with pytest.raises(ValueError, match="resolved"):
        fit_response([[1, 1], [1, 1], [1, 2]], [[1], [2], [3]], weights=[1, 1, 0])
