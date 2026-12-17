from dataclasses import replace

import numpy as np
import pytest

from msdesign.adapters.simion import read_flight
from msdesign.adapters.simion.requests import birth_binding
from msdesign.analysis.beam import final_transmission, transmission
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import arrival_slope, coaxial_example
from msdesign.components.orthogonal_accelerator import focus_distance_m, three_zone
from msdesign.components.single_reflection_tof import Reflectron
from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign.fields.electric import AxialField
from msdesign.geometry.electrodes import Electrode
from msdesign.geometry.layout import Instance, Layout
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing.axial_exact import trace_axial
from msdesign.tracing.reference import trace_reference
from msdesign.tracing.terminal import TerminalReason
from research.oa_single_reflection_tof.run import demonstration, historical


def release(z, v, *, x=0., t=0., charge=1):
    return ParticleRelease(species=ion(100., charge), particle_id=[19], weight=[2.5],
                            time_s=[t], position_m=[[x, 0., z]], velocity_m_s=[[0., 0., v]])


def test_geometry_snapshots_nested_dimensions_and_rejects_bad_profiles():
    center, widths, cut = [0., 0.], [.004, .003], [[0., 0., .005], [.001]*3]
    body = Electrode("body", "repeller", 0., .01, widths, center, cuts_m=[cut])
    plane = ObservationPlane.axial("grid", .01, center_xy_m=center, half_widths_m=widths)
    center[0] = widths[1] = cut[0][0] = .02
    assert body.contains((.002, 0., .005)) and not body.contains((0., 0., .005))
    assert plane.in_aperture((.002, 0., .01)) and not plane.in_aperture((0., .004, .01))
    for bad in ((.002,), None, (.004, False), (.004, np.nan)):
        with pytest.raises(ValueError):
            replace(body, outer=bad)
    with pytest.raises(ValueError):
        replace(body, inner=.002)
    with pytest.raises(ValueError):
        replace(body, group="")
    rotation = np.eye(3)
    pose = Placement(rotation, [0, 0, 0])
    rotation[0, 0] = -1
    assert pose == Placement() and pose != Placement(translation_m=[1e-14, 0, 0])
    assert pose.position([1, 2, 3]).tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        pose.rotation.setflags(write=True)


def test_repeated_design_has_independent_poses_electrodes_and_directed_planes():
    from types import SimpleNamespace
    from msdesign.adapters.comsol.geometry import projection
    from msdesign.adapters.simion.single_reflection import project_sr

    parent = Placement([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [.20, .04, 0])
    child = Placement([[1, 0, 0], [0, 0, -1], [0, 1, 0]], [.01, 0, -.02])
    pose = parent.compose(child)
    points = [[.01, .02, -.03], [-.04, .03, .02]]
    np.testing.assert_allclose(pose.position(points), parent.position(child.position(points)))
    np.testing.assert_allclose(pose.local_position(pose.position(points)), points)
    np.testing.assert_allclose(pose.local_vector(pose.vector(points)), points)
    for bad in ([0, 0], [1, 2, np.inf], [np.nan, 0, 1]):
        with pytest.raises(ValueError):
            pose.position(bad, allow_absent=True)
    with pytest.raises(ValueError):
        Placement(np.diag([-1, 1, 1]))

    front, _ = coaxial_example().layout.instances
    other = Instance("second", front.component, pose)
    layout = Layout("double", [front, other])
    assert layout.containing(pose.position([0, 0, -.0005])) == (("second", "repeller"),)
    assert layout.containing([0, 0, -.0005]) == (("oa", "repeller"),)
    exit_plane = layout.planes[-1]
    assert exit_plane.key == ("second", "exit_grid")
    assert exit_plane.normal == (1, 0, 0)
    assert exit_plane.width_axis == (0, 1, 0)
    assert exit_plane.signed_distance_m(pose.position([0, 0, .021])) == pytest.approx(.001)
    with pytest.raises(ValueError, match="正 z"):
        _ = exit_plane.z_m
    with pytest.raises(ValueError, match="实例名"):
        Layout("double", [front, front])
    with pytest.raises(ValueError, match="实体名称"):
        bad = replace(front.component, electrodes=front.electrodes * 2)
        Layout("dup", [replace(front, component=bad)]).containing([0, 0, 0])
    with pytest.raises(ValueError, match="实体电极"):
        _ = Instance("bad", SimpleNamespace(electrodes=(exit_plane,))).electrodes
    with pytest.raises(ValueError, match="旋转"):
        projection(layout)
    with pytest.raises(ValueError, match="旋转"):
        project_sr(coaxial_example(oa_placement=pose))
    with pytest.raises(ValueError, match="位移"):
        shifted, source = demonstration(tof_placement=Placement(translation_m=[.001, 0, 0]))
        shifted.trace(source, tracer=trace_axial, stop_s=60e-6)


def test_step_packages_keep_named_instances_and_simion_uses_placed_millimetres(tmp_path):
    import json
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import cold_read, export_step, export_simion_stl
    from msdesign.components.rf_multipole import CircularQuadrupole

    rods = CircularQuadrupole(.004, .0045, .001, .009)
    one = Instance("first", rods)
    two = Instance("second", rods, Placement(translation_m=(.05, .02, 0.)))
    layout = Layout("double", (one, two))
    path = export_step(layout, tmp_path/"delivery", mode="parts")
    assert len(cold_read(path, layout)) == 8
    meta = path/"geometry.json"
    original = meta.read_text()
    members = json.loads(original)["members"]
    assert len(list(path.rglob("*.step"))) == 9
    assert len({(m["instance"], m["group"]) for m in members}) == 4
    with pytest.raises(FileExistsError):
        export_step(layout, path, mode="parts")
    meta.write_text(original.replace('"group": "x"', '"group": "y"'))
    with pytest.raises(ValueError, match="索引"):
        cold_read(path, layout)
    meta.write_text(original)
    (path/members[0]["file"]).write_bytes((path/members[4]["file"]).read_bytes())
    with pytest.raises(ValueError, match="STEP"):
        cold_read(path, layout)
    single = export_step(one, tmp_path/"one.step")
    assert len(cold_read(single, one)) == 4

    folder = export_simion_stl(two, tmp_path/"stl", deflection_m=1e-5, angle_rad=.1)
    meshes = json.loads((folder/"geometry.json").read_text())
    assert meshes["unit"] == "mm" and len(meshes["members"]) == 4
    assert not list(folder.glob("*.step"))
    for row in meshes["members"]:
        part = folder/row["file"]
        count, = np.fromfile(part, offset=80, count=1, dtype="<u4")
        # Binary STL stores one normal, three vertices and two attribute bytes per triangle.
        faces = np.fromfile(part, offset=84, dtype=[("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
        assert count == len(faces) > 0
        xyz = faces["v"].reshape(-1, 3)
        electrode = next(e for e in two.electrodes if e.name == row["body"])
        low, high = electrode.translated(two.placement.translation_m).bounds_m
        np.testing.assert_allclose([xyz.min(axis=0), xyz.max(axis=0)], np.multiply([low, high], 1000),
                                   atol=.011, rtol=0.)


def test_voltage_candidates_keep_original_instrument_and_rederive_fields():
    instrument, source = demonstration()
    oa, mirror = (part.component for part in instrument.layout.instances)
    for mapping in (replace(instrument).drives, oa.potentials_v, mirror.potentials_v):
        with pytest.raises(TypeError):
            mapping["repeller"] = 101.
    assert oa.field.ez_v_m[0] == 6000. and mirror.field.ez_v_m[-1] == -2000.
    volts = {**oa.potentials_v, "repeller": 101.}
    changed = replace(oa, potentials_v=volts)
    volts.clear()
    assert changed.field.ez_v_m[0] == 6200. and oa.field.ez_v_m[0] == 6000.
    endpoints = [0, 240]
    stronger = replace(mirror, endpoint_voltages_v=endpoints)
    endpoints[1] = 300
    ring = "reflectron_stage1_ring_1"
    assert stronger.field.ez_v_m[-1] == -2400. and stronger.potentials_v[ring] == 60.
    assert mirror.field.ez_v_m[-1] == -2000. and mirror.potentials_v[ring] == 50.
    with pytest.raises(ValueError):
        replace(mirror, ring_counts=(True,))
    with pytest.raises(ValueError):
        replace(mirror, stages_m=(.05, .05))
    with pytest.raises(ValueError):
        replace(instrument, drives={"typo": StaticDrive(10)})

    def arrival(case):
        trace = case.trace(source, tracer=trace_axial, stop_s=60e-6)
        return trace.observation.select(plane="detector", direction=-1).time_s

    original = arrival(instrument)
    drives = {**instrument.drives, "repeller": replace(instrument.drives["repeller"], amplitude_v=101)}
    candidate = replace(instrument, drives=drives)
    drives.clear()
    assert len(original) == 3 and np.all(arrival(candidate) != original)
    np.testing.assert_array_equal(arrival(instrument), original)


def test_boundary_launch_uses_force_at_actual_clock_without_zero_time_switches():
    source = release(0., 0.)
    plane = ObservationPlane.axial("out", .0005)
    edges = [-.001, 0., .001]
    for values in ([-100, 100], [100, -100], [0, 100]):
        field = AxialField(edges, values)
        with pytest.raises(ValueError, match="加速度方向"):
            trace_axial(source, field, planes=(plane,), stop_s=1e-5)
        with pytest.raises(ValueError, match="加速度方向"):
            trace_reference(source, field=field, plane_z_m=plane.z_m, direction=1, stop_s=1e-5)

    for z, sign, strength in ((0., 1, 200.), (0., -1, 100.), (.001, -1, 200.)):
        field = AxialField(edges, [sign*100., sign*200.])
        target = replace(plane, center_m=(0., 0., z+sign*.0005))
        births = release(z, 0.)
        exact = trace_axial(births, field, planes=(target,), stop_s=1e-5)
        ref = trace_reference(births, field=field, plane_z_m=target.z_m, direction=sign, stop_s=1e-5)
        expected = np.sqrt(.001 / (strength * births.species.charge_to_mass_c_kg))
        assert exact.observation.time_s == pytest.approx([expected], abs=1e-14)
        assert ref.time_s == pytest.approx([expected], abs=1e-14)

    flat = AxialField(edges, [0., 0.])
    waiting = trace_axial(source, flat, planes=(plane,), stop_s=1e-5)
    assert waiting.terminal[0][1] == 1e-5 and len(waiting.segments) == 1
    assert not len(waiting.observation.time_s)
    assert trace_reference(source, field=flat, plane_z_m=plane.z_m, direction=1,
                           stop_s=1e-5).terminal_reason == (TerminalReason.STATIONARY,)
    drives = (PulseDrive(-.2, 2e-6, 9e-6), PulseDrive(-.1, 2e-6, 9e-6), StaticDrive(0))
    trace = trace_axial(source, flat, planes=(replace(plane, center_m=(0., 0., -.0005)),),
                        voltage_drives=drives, stop_s=1e-5)
    assert trace.segments[0].end_s == 2e-6 and trace.segments[1].zone == 0
    assert all(s.end_s > s.start_s for s in trace.segments)
    assert trace.observation.direction.tolist() == [-1]
    with pytest.raises(ValueError, match="加速度方向"):
        trace_axial(source, flat, planes=(plane,), stop_s=1e-5,
                    voltage_drives=(StaticDrive(0), drives[1], StaticDrive(0)))


def test_reflection_oracle_tangent_and_reentry():
    mirror = Reflectron(drift_m=.1, stages_m=(.08,), endpoint_voltages_v=(0., 160.))
    source = release(0., 13891.388135)
    tangent_z = .1 + source.velocity_m_s[0,2]**2/(2*2000*source.species.charge_to_mass_c_kg)
    tangent = ObservationPlane.axial("touch", tangent_z)
    result = trace_axial(source, mirror.field, planes=(*mirror.planes, tangent),
                         stop_s=40e-6, backplate=True)
    obs = result.observation
    detector = obs.select(plane="detector", direction=-1, crossing=1)
    assert detector.time_s[0] == pytest.approx(28.794818496e-6, abs=2e-10)
    assert detector.velocity_m_s[0,2] == pytest.approx(-13891.388135, abs=2e-4)
    turn = result.turns[0]
    assert turn[1] == pytest.approx(14.397409248e-6, abs=2e-10)
    assert turn[2][2] == pytest.approx(.15, abs=1e-7)
    assert not len(obs.select(plane="detector", direction=1).time_s)
    assert not len(obs.select(plane="touch", direction=1).time_s)
    assert not len(obs.select(plane="touch", direction=-1).time_s)
    assert len(obs.select(plane="mirror_entrance", direction=1).time_s) == 1
    assert len(obs.select(plane="mirror_entrance", direction=-1).time_s) == 1


@pytest.mark.parametrize(("energy", "turn_zone"), [(60.,1),(170.,2),(250.,None)])
def test_two_stages_and_backplate(energy, turn_zone):
    mirror = Reflectron(drift_m=.1, stages_m=(.05,.05), endpoint_voltages_v=(0.,100.,200.))
    species = ion(100.,1)
    source = release(0., np.sqrt(2*energy*species.charge_to_mass_c_kg))
    result = mirror.trace(source, tracer=trace_axial, stop_s=1e-4)
    if turn_zone is None:
        assert result.observation.terminal_reason == (TerminalReason.COLLISION,)
        assert result.terminal[0][2][2] == pytest.approx(.2)
        detector = result.observation.select(plane="detector", direction=-1)
        assert not len(detector.time_s)
        with pytest.raises(ValueError, match="结局未知.*collision"):
            final_transmission(source, detector)
    else:
        assert result.turns[0][3] == turn_zone


@pytest.mark.parametrize(("x", "count"), [(.01, 1), (.01001, 0)])
def test_effective_radius(x, count):
    mirror = Reflectron(drift_m=.1, stages_m=(.08,), endpoint_voltages_v=(0.,160.),
                        detector_radius_m=.01, detector_thickness_m=.001)
    result = mirror.trace(release(0., 13891.388135, x=x), tracer=trace_axial, stop_s=40e-6)
    assert len(result.observation.select(plane="detector", direction=-1).time_s) == count
    assert result.terminal[0][-1] == (TerminalReason.OBSERVED if count else TerminalReason.DOMAIN_EXIT)


def test_directed_stop_and_downstream_outcome():
    source = release(.008, -1000.)
    field = AxialField([0., .01], [0.])
    planes = (ObservationPlane.axial("detector", .006, "first"), ObservationPlane.axial("detector", .005, "second"),
              ObservationPlane.axial("coincident", .005), ObservationPlane.axial("later", .004))

    def trace(stop_on=None, observed=planes):
        return trace_axial(source, field, planes=observed, stop_s=6e-6, stop_on=stop_on)

    for stop in (None, (("second", "detector"), 1)):
        full = trace(stop)
        assert full.terminal[0][1] == 6e-6
        assert final_transmission(source, full.observation.select(plane="later", direction=-1)) == 1.
    for name in ("detector", "probe"):
        observed = (planes[0], replace(planes[1], name=name), *planes[2:])
        stopped = trace((("second", name), -1), observed)
        assert stopped.observation.time_s == pytest.approx([2e-6, 3e-6, 3e-6])
        assert stopped.terminal[0][1] == stopped.observation.time_s[-1]
        assert stopped.terminal[0][-1] == TerminalReason.OBSERVED
        later = stopped.observation.select(plane="later", direction=-1)
        assert transmission(source, later) == 0.
        with pytest.raises(ValueError, match="结局未知.*ID 19.*observed"):
            final_transmission(source, later)
    with pytest.raises(ValueError, match="唯一确定"):
        trace(("detector", -1))
    with pytest.raises(ValueError, match="方向"):
        trace((("second", "detector"), 0))


def test_oa_divided_energy_focus_and_signed_particle():
    oa = three_zone(edges_m=(0., .005, .01, .02), potentials_v=(100.,70.,70.,0.))
    q_m = ion(100.,1).charge_to_mass_c_kg
    positions = np.array([.001999, .002, .002001])
    time, speed = [], []
    for z in positions:
        result = oa.trace(release(z, 0.), tracer=trace_axial, stop_s=20e-6)
        exit = result.observation.select(plane="exit_grid", direction=1)
        time.append(exit.time_s[0])
        speed.append(exit.velocity_m_s[0,2])
        assert speed[-1]**2 == pytest.approx(2*q_m*(100.-6000*z))
    focus = focus_distance_m(positions,time,speed)
    assert abs(np.polyfit(positions, np.array(time)+focus/np.array(speed),1)[0]) < 1e-12
    assert focus_distance_m([0.,1.], [1.,2.], [1.,.5]) == -1.
    negative = oa.trace(release(.002, 500., charge=-1), tracer=trace_axial, stop_s=20e-6)
    assert negative.turns[0][2][2] < .005
    assert not len(negative.observation.select(plane="intermediate_grid_1", direction=1).time_s)


def test_cutoff_and_clock():
    instrument, source = demonstration()
    long = instrument.trace(source, tracer=trace_axial, stop_s=60e-6)
    assert long.observation.terminal_reason == (TerminalReason.OBSERVED,)*3
    short = instrument.trace(source, tracer=trace_axial, stop_s=11e-6)
    assert short.observation.terminal_reason == (TerminalReason.DURATION,)*3
    arrivals = short.observation.select(plane="detector", direction=-1)
    assert transmission(source, arrivals) == 0.
    with pytest.raises(ValueError, match="结局未知"):
        final_transmission(source, arrivals)
    for segment in short.segments:
        full = next(s for s in long.segments if (s.particle_id,s.start_s)==(segment.particle_id,segment.start_s))
        np.testing.assert_array_equal(full.state(segment.end_s), segment.state(segment.end_s))
    delay = 50e-6
    shifted = replace(instrument, drives={name:replace(d,start_s=d.start_s+delay,stop_s=d.stop_s+delay)
                                         for name,d in instrument.drives.items()})
    delayed = replace(source,time_s=source.time_s+delay)
    copy = shifted.trace(delayed,tracer=trace_axial,stop_s=60e-6+delay)
    np.testing.assert_allclose(copy.observation.time_s-delay,long.observation.time_s,rtol=0,atol=1e-16)
    late_birth = instrument.trace(replace(source,time_s=source.time_s+13e-6),tracer=trace_axial,stop_s=60e-6)
    assert not len(late_birth.observation.select(plane="detector",direction=-1).time_s)
    first = [s for s in long.segments if s.particle_id == 1]
    assert first[0].end_s == 2e-6 and first[0].acceleration_m_s2 == 0.
    drive = PulseDrive(7.,2e-6,4e-6,3.)
    np.testing.assert_array_equal(drive.voltage_v([0.,2e-6,3e-6,4e-6,5e-6]), [3,10,10,3,3])


def test_slope_reuses_only_matching_baseline_and_reports_unobserved_ids():
    instrument, source = demonstration()
    stop = 33.3558e-6
    baseline = instrument.trace(source, tracer=trace_axial, stop_s=stop)
    calls = []

    def counted(births, field, **conditions):
        calls.append(births)
        return trace_axial(births, field, **conditions)

    def slope(trace):
        return arrival_slope(instrument, source, tracer=counted, stop_s=stop,
                             delta_z_m=1e-5, base_trace=trace)

    other = coaxial_example(potentials_v=(100., 70., 70., 0.))
    with pytest.raises(ValueError, match="电压驱动"):
        slope(other.trace(source, tracer=trace_axial, stop_s=stop))
    with pytest.raises(ValueError, match="截止"):
        slope(instrument.trace(source, tracer=trace_axial, stop_s=60e-6))
    with pytest.raises(ValueError, match="母群"):
        slope(instrument.trace(replace(source, time_s=source.time_s+1e-6), tracer=trace_axial, stop_s=stop))
    with pytest.raises(ValueError, match="覆盖不足"):
        slope(replace(baseline, observation=replace(baseline.observation, complete=False)))
    assert not calls
    result = slope(baseline)
    assert len(calls) == 4
    assert result["unobserved_ids_per_run"] == [[1], [1], [], [1], []]
    assert result["stable_ids"] == [2, 3]
    assert result == slope(None)
    assert len(calls) == 9


def test_historical_membership():
    assert historical().layout.containing((.058,0.,-.0005)) == (("oa","shield_wall"),("tof","detector"))


@pytest.mark.parametrize("birth", [0., 80e-6])
def test_clock_origin_preserves_near_critical_events(birth):
    q_m = ion(100., 1).charge_to_mass_c_kg
    mirror = Reflectron(drift_m=.1, stages_m=(.05, .05), endpoint_voltages_v=(0., 100., 200.))
    for energy, reason in ((200.-1e-8, TerminalReason.DOMAIN_EXIT),
                           (200., TerminalReason.COLLISION),
                           (200.+1e-8, TerminalReason.COLLISION)):
        source = release(0., np.sqrt(2*energy*q_m), t=birth)
        flight = mirror.trace(source, tracer=trace_axial, stop_s=birth+100e-6)
        assert flight.observation.terminal_reason == (reason,)
    mirror = Reflectron(drift_m=.1, stages_m=(.08,), endpoint_voltages_v=(0., 160.))
    close_planes = tuple(ObservationPlane.axial(name, .11+offset) for name, offset in
                         (("below", -1e-13), ("touch", 0.), ("above", 1e-13)))
    source = release(0., np.sqrt(40*q_m), t=birth)
    obs = trace_axial(source, mirror.field, planes=close_planes, stop_s=birth+100e-6).observation
    assert obs.plane_index.tolist() == [0, 0]
    assert obs.direction.tolist() == [1, -1]


@pytest.mark.parametrize(("duration_us", "expected"), [(5, 0.), (10, 1.), (15, 1.)])
def test_cutoff_agrees_across_techniques(tmp_path, duration_us, expected):
    (tmp_path/"fly_started").write_bytes(b"started\n")
    (tmp_path/"fly_completed").write_bytes(b"completed\n")
    (tmp_path/"trajectory.csv").write_text(
        "kind,ion,tof_us,x_mm,y_mm,z_mm,vx_mm_us,vy_mm_us,vz_mm_us,instance,splat\n"
        "birth,1,0,0,0,0,0,0,1,1,0\n"
        f"duration,1,{duration_us},0,0,{duration_us},0,0,1,1,0\n",
        encoding="ascii",
    )
    source = release(0., 1000., t=80e-6)
    (tmp_path/"config.lua").write_text(birth_binding(source) + "\nreturn {}\n")
    field = AxialField([0., .02], [0.])
    plane = ObservationPlane.axial("exit", .01)
    stop_s = 80e-6+duration_us*1e-6
    observations = (
        trace_axial(source, field, planes=(plane,), stop_s=stop_s).observation,
        trace_reference(source, field=field, plane_z_m=.01, direction=1, stop_s=stop_s),
        read_flight(tmp_path, source, (plane,)),
    )
    for obs in observations:
        selected = obs.select(plane="exit", direction=1)
        assert transmission(source, selected) == expected
        if expected:
            assert final_transmission(source, selected) == 1.
        else:
            with pytest.raises(ValueError, match="结局未知"):
                final_transmission(source, selected)
        missing = replace(selected, terminal_reason=(TerminalReason.DATA_MISSING,))
        with pytest.raises(ValueError, match="覆盖不足"):
            transmission(source, missing)
