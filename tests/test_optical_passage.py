import numpy as np
import pytest

from msdesign.analysis.beam import transmission
from msdesign.analysis.comparison import ray_passage
from msdesign.analysis.optics import drift
from msdesign.analysis.sensitivity import fit_response
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.electrostatic_lens.aberrations import parallel_fan
from msdesign.components.electrostatic_lens.electrodes import Ring, RoundLens
from msdesign.components.electrostatic_lens.paraxial import AxisPotential, paraxial
from msdesign.components.multipole import RoundRodQuadrupole
from msdesign.fields.electric import UniformField
from msdesign.fields.query import FieldSample, FieldStatus
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles.release import ParticleRelease
from msdesign.physics.kinematics import speed_m_s
from msdesign.physics.species import ion
from msdesign.tracing import trace_field
from msdesign.tracing.boundaries import electrode_walls


P = ion(100, 1)


def _screen(plane):
    return plane.key, Placement(translation_m=plane.center_m)


def test_off_channel_doublet_tail_is_outside_the_rod_and_the_model():
    # Recorded ID 11 at the high-z entrance of the second lens of a reverse-going beam.
    q = RoundRodQuadrupole(.0014, .0002, -.0315, -.0285)
    mount = Mount("Q2", q, Placement(translation_m=(0., -.055, 0.)))
    layout = Assembly((mount,)).layout("doublet", planes=True)
    point = np.array([-.0586, -53.1162, -28.5])*.001
    assert not layout.planes[-1].in_aperture(point)
    assert layout.containing(point) == ()
    assert layout.containing([0., -.0534, -.03]) == (("Q2", "y_plus"),)


def test_combined_guide_and_lens_keep_bypass_contact_and_geometric_acceptance_separate():
    # Historical dimensions. Zero-field control, deliberately add a ray outside the entire assembly.
    q = RoundRodQuadrupole(.001, .0005, -.0025, -.0005)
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
    linear, cubic, chromatic = fine.coefficients[[1, 3, 5], 0]
    assert linear == pytest.approx(height_response(0.), rel=1e-6)
    assert chromatic == pytest.approx((height_response(1e-5)-height_response(-1e-5))/2e-5, rel=.002)
    assert cubic < 0 and cubic == pytest.approx(coarse.coefficients[3, 0], rel=.005)
    assert fine.coefficients[2, 1] < 0
    assert np.all(abs(fine.residuals).max(axis=0) < .25*abs(coarse.residuals).max(axis=0))
    with pytest.raises(ValueError, match="resolved"):
        fit_response([[1, 1], [1, 1], [1, 2]], [[1], [2], [3]], weights=[1, 1, 0])
