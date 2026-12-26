from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest

from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.electrostatic_deflector.plates import (
    ParallelPlates, gap_for_angle_m, length_for_angle_m, length_for_shift_m,
)
from msdesign.components.electrostatic_deflector.sector import CenteredWindow, ElectricSector, SectorChange
from msdesign.components.magnetic_deflector.sector import MagneticSector
from msdesign.fields.samples import FieldStatus
from msdesign.geometry.curves import Arc
from msdesign.geometry.placement import Placement
from msdesign.geometry.sector import SectorWindow
from msdesign.particles.release import ParticleRelease
from msdesign.physics.kinematics import kinetic_energy_j, speed_m_s
from msdesign.physics.species import ion
from msdesign.tracing import trace_field
from msdesign.tracing.boundaries import electrode_walls


P = ion(100, 1)
K = 1000*P.charge_c
R = .05


def test_finite_steering_gap_recovery_and_first_contact():
    plates = ParallelPlates(.004, .012, .02, .0005)
    setup = Assembly((Mount("steer", plates),))
    geometry = setup.layout("beam", planes=True)
    assert setup.wiring().inputs == {("steer", "lower"), ("steer", "upper")}
    source = ParticleRelease(P, [53], [1.], [0.], [[0., 0., 0.]], [[0., 0., speed_m_s(P, K)]])
    exit_plane = geometry.planes[-1]
    wall = electrode_walls(geometry.electrode_geometry, action="stop")
    for value in (30., -120.):
        result = plates.deflect(P, axial_energy_j=K, difference_v=value, drift_m=.03)
        field = plates.ideal_field(lower_v=10.+value, upper_v=10., instance="steer")
        flight = trace_field(source, field, planes=(exit_plane,), stop_on=(exit_plane, 1),
                             boundaries=wall, duration_s=1e-6, max_step_s=3e-8)
        if value < 0:
            assert result.angle_rad is None
            assert flight.contacts[0].incident.position_m[2] == pytest.approx(result.contact_z_m)
            with pytest.raises(ValueError, match="intercepts"):
                plates.voltage_v(P, axial_energy_j=K, target_y_m=-.005)
        else:
            assert flight.observation.position_m[0, 1] == pytest.approx(result.exit_y_m)
            assert plates.voltage_v(P, axial_energy_j=K, angle_rad=result.angle_rad) == pytest.approx(value)
            assert plates.voltage_v(P, axial_energy_j=K, target_y_m=result.target_y_m,
                                    drift_m=.03) == pytest.approx(value)
            assert length_for_angle_m(P, axial_energy_j=K, angle_rad=result.angle_rad,
                                      field_v_m=value/plates.gap_m) == pytest.approx(plates.length_m)
            assert length_for_shift_m(P, axial_energy_j=K, field_v_m=value/plates.gap_m,
                                      target_y_m=result.target_y_m, drift_m=.03) == pytest.approx(plates.length_m)
            assert gap_for_angle_m(P, axial_energy_j=K, angle_rad=result.angle_rad, difference_v=value,
                                   length_m=plates.length_m) == pytest.approx(plates.gap_m)


@pytest.mark.parametrize("shape, sweep", [
    ("cylinder", pi/2), ("cylinder", pi/sqrt(2)), ("cylinder", pi), ("sphere", pi/2), ("sphere", pi),
    ("magnetic", -pi/2), ("magnetic", pi)])
def test_orbit_radial_dispersion_and_angular_focus_against_continuous_motion(shape, sweep):
    window = SectorWindow(.045, .055, .01, sweep)
    magnet = shape == "magnetic"
    pose = Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)), (.01, .02, 0.))
    if magnet:
        part = MagneticSector(window)
        b = part.magnetic_t(P, radius_m=R, kinetic_j=K)
        assert abs(b) == pytest.approx(.91057211258)
        assert part.radius_m(P, magnetic_t=b, kinetic_j=K) == pytest.approx(R)
        with pytest.raises(ValueError, match="direction"):
            part.radius_m(P, magnetic_t=-b, kinetic_j=K)
        field = part.ideal_field(magnetic_t=b, placement=pose, instance="arc")
    else:
        part = ElectricSector(window, .001, shape)
        vs = part.voltages_v(P, radius_m=R, kinetic_j=K, orbit_v=15.)
        assert vs["outer"]-vs["inner"] == pytest.approx(401.341391 if shape == "cylinder" else 404.040404)
        field = part.ideal_field(inner_v=vs["inner"], outer_v=vs["outer"], placement=pose, instance="arc")
        assert field.field.potential_v(pose.position((R, 0., 0.)), 0.) == pytest.approx(15.)
    assert field.sample(pose.position((0., -np.sign(sweep)*R, 0.)), 0.).status == FieldStatus.OUTSIDE
    optics = part.optics(radius_m=R)
    h = 1e-5
    delta = np.array([0., -h, h, 0., 0., 0., 0.])
    slope = np.array([0., 0., 0., -h, h, 0., 0.])
    vertical = np.array([0., 0., 0., 0., 0., -h, h])
    speed = speed_m_s(P, K)*(1+delta if magnet else np.sqrt(1+delta))
    velocity = np.column_stack((slope, np.full(7, np.sign(sweep)), vertical))
    velocity *= (speed/np.linalg.norm(velocity, axis=1))[:, None]
    initial = pose.position((R, 0., 0.))
    source = ParticleRelease(P, np.arange(1, 8), np.ones(7), np.zeros(7), np.tile(initial, (7, 1)),
                             pose.vector(velocity))
    plane = part.planes[-1].placed(pose, instance="arc")
    kwargs = {"magnetic_field" if magnet else "field": field}
    flight = trace_field(source, **kwargs, planes=(plane,), stop_on=(plane, 1),
                         duration_s=5e-6, max_step_s=1e-7)
    obs = flight.observation
    order = np.argsort(obs.particle_id)
    points = pose.local_position(obs.position_m[order])
    velocities = pose.local_vector(obs.velocity_m_s[order])
    assert len(points) == 7
    assert points[0] == pytest.approx(window.orbit(R).position_m(abs(sweep)*R), abs=2e-11)
    assert obs.time_s[order[0]] == pytest.approx(abs(sweep)*R/speed[0], abs=1e-14)
    radial = np.array([np.cos(sweep), np.sin(sweep), 0.])
    assert (points[2]-points[1]) @ radial/(2*h) == pytest.approx(optics.dispersion_m, abs=1e-8)
    assert (points[4]-points[3]) @ radial/(2*h) == pytest.approx(optics.radial.b_m, abs=1e-8)
    assert (points[6, 2]-points[5, 2])/(2*h) == pytest.approx(optics.vertical.b_m, abs=1e-8)
    if magnet:
        np.testing.assert_allclose(kinetic_energy_j(P, velocities), kinetic_energy_j(P, velocity), rtol=2e-9, atol=0)


def test_cardinal_angle_does_not_hide_real_small_turns():
    assert Arc((0., 0.), 1., 0., pi).position_m(1.)[1] == 0.
    assert Arc((0., 0.), 1., 0., np.nextafter(pi, 0.)).position_m(1.)[1] > 0.
    half_turn = MagneticSector(SectorWindow(.045, .055, .01, pi)).optics(radius_m=R)
    assert half_turn.radial.cardinal is None and half_turn.dispersion_slope == 0.
    assert half_turn.radial.image(object_distance_m=0.) == (0., -1.)
    assert half_turn.radial.image(object_distance_m=None).distance_m is None
    assert half_turn.vertical.b_m == pytest.approx(pi*R)


def test_fixed_energy_mass_dispersion_in_the_same_magnetic_field():
    part = MagneticSector(SectorWindow(.045, .055, .01, pi/2))
    field = part.ideal_field(magnetic_t=part.magnetic_t(P, radius_m=R, kinetic_j=K), instance="magnet")
    plane = part.planes[-1]
    for mass in (99.9, 100.1):
        particle = ion(mass, 1)
        src = ParticleRelease(particle, [1], [1.], [0.], [[R, 0., 0.]], [[0., speed_m_s(particle, K), 0.]])
        obs = trace_field(src, magnetic_field=field, planes=(plane,), stop_on=(plane, 1),
                          duration_s=3e-6, max_step_s=1e-7).observation
        # Exact displaced cyclotron circle intersecting the outgoing radial face.
        radius = R*sqrt(mass/100.)
        y = sqrt(radius**2-(R-radius)**2)
        assert obs.position_m[0, 1] == pytest.approx(y, abs=1e-11)
        assert (y-R)/(radius/R-1.) == pytest.approx(part.optics(radius_m=R).dispersion_m, rel=.0003)


def test_nested_magnetic_branch_does_not_invent_or_drop_electric_inputs():
    from msdesign.assemblies.measurements import sites

    w = SectorWindow(.045, .055, .01, pi/2)
    sub = Assembly((Mount("magnet", MagneticSector(w)),))
    pair = Assembly((Mount("electric", ElectricSector(w, .001, "sphere")), Mount("branch", sub)))
    assert pair.wiring().inputs == {("electric", "inner"), ("electric", "outer")}
    assert len(pair.layout("pair", planes=True).planes) == 4
    sphere = pair.extract("electric")
    assert pair.frame("electric", "exit").translation_m[1] == pytest.approx(R)
    plane = sphere.planes[-1]
    envelope = sites(sphere)["exit"].frame.translation_m[1]
    assert envelope < R
    assert envelope + plane.half_widths_m[0] == pytest.approx(w.outer_m)
    assert envelope - plane.half_widths_m[0] == pytest.approx(sqrt(w.inner_m**2-(w.height_m/2)**2))
    assert sub.wiring() == ()


def test_asymmetric_metal_follows_only_selected_dimensions():
    from msdesign.components.electrostatic_deflector.plates import PlateChange

    upper = PlateChange("upper", length_m=.016, thickness_m=.002, adjustment=Placement(translation_m=(0, .001, 0)))
    plates = ParallelPlates(.004, .012, .02, .0005, (upper,))
    lower, top = (e.body for e in plates.electrodes)
    assert top.bounds_m[0][1] == pytest.approx(.003)
    assert lower.bounds_m[1][1] == pytest.approx(-.002)
    assert replace(plates, thickness_m=.001).electrodes[1].body == top
    assert replace(plates, width_m=.014).electrodes[1].body.shape.width_m == .014
    with pytest.raises(ValueError, match="installed"):
        plates.deflect(P, axial_energy_j=K, difference_v=30.)
    with pytest.raises(ValueError, match="overlap"):
        replace(plates, changes=(replace(upper, adjustment=Placement(translation_m=(0, -.004, 0))),))

    w = CenteredWindow(R, .01, .01, -pi/2)
    symmetric = ElectricSector(w, .001, "cylinder")
    mounted = replace(symmetric, window=replace(w, gap_m=.012))
    assert mounted.frames["exit"].translation_m == pytest.approx((0., -R, 0.))
    assert mounted.opening.inner_m == pytest.approx(R-.006)
    altered = replace(mounted, changes=(SectorChange("outer", .002, .014, .01, -.02),))
    assert altered.electrodes[0] == mounted.electrodes[0]
    outer = altered.electrodes[1].body
    assert outer.placement.rotation[1, 0] == pytest.approx(-np.sin(.01))
    assert outer.bounds_m[1][2] == pytest.approx(.007)
    with pytest.raises(ValueError, match="installed"):
        altered.optics(radius_m=R)


def test_native_cad_radial_band_and_flat_end_volume():
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery.queries import contains, measure_solid
    from msdesign.adapters.cadquery.step import placed_solids

    for shape in ("sphere", "cylinder"):
        part = ElectricSector(CenteredWindow(R, .010, .01, -pi), .001, shape,
                              (SectorChange("outer", .002, .014, .01, -.02),))
        mounted = Assembly((Mount("turn", part),))
        solids = placed_solids(mounted.layout("bend").electrode_geometry)
        inner = solids["turn", "inner"]
        assert measure_solid(inner).volume_m3 == pytest.approx(pi*(.045**2-.044**2)*.005, rel=1e-8)
        v = measure_solid(solids["turn", "outer"]).volume_m3
        assert v == pytest.approx((pi-.03)*(.057**2-.055**2)*.007, rel=1e-8)
        assert contains(inner, (0., -.0445, 0.))
        assert not contains(inner, (0., .0445, 0.))
        assert contains(inner, (0., -.0449, .0045)) == (shape == "cylinder")
