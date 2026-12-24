from dataclasses import replace

import numpy as np
import pytest

from msdesign import particles, physics, tracing
from msdesign.analysis.beam.passage import transmission
from research.compact_mr.injection import injection_from_oa
from msdesign.fields.electric import AxialField
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.store.codecs.observations import read_observations, write_observations
from msdesign.tracing.observations import Observation
from msdesign.tracing.terminal import StopReason, TrackEnd


def test_oa_mr_handoff_preserves_birth_and_transforms_the_phase_space():
    source = particles.ParticleRelease(
        species=physics.ion(100, 1), time_s=[2e-6], particle_id=[17], weight=[2.5],
        role="reference", weight_kind="importance", weight_basis="paired perturbation",
        position_m=[[.0001, .0002, .001]], velocity_m_s=[[3, 5, 0]],
    )
    field = AxialField.from_potentials((0., .004, .01, .012), (100, 50, 0, 0))
    plane = ObservationPlane.axial("exit", field.edges_m[-1], "oa")
    trace = tracing.trace_axial_reference(source, field, planes=(plane,), duration_s=5e-6)
    oa_obs = trace.observation.select(plane=plane, direction=1)
    placement = Placement([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [.1, -.02, .03])
    launch = injection_from_oa(source, oa_obs, placement)
    with pytest.raises(ValueError, match="(?i)first"):
        injection_from_oa(source, oa_obs.select(plane=plane, direction=1, crossing=2), placement)
    x, y, z = oa_obs.position_m[0]
    vx, vy, vz = oa_obs.velocity_m_s[0]
    assert launch.source is source and launch.oa_observation is oa_obs
    assert launch.entrance.description == {**source.description, "state_kind": "crossing"}
    assert launch.entrance.time_s == pytest.approx(oa_obs.time_s)
    assert launch.entrance.position_m[0] == pytest.approx([.1 + x, -.02 + z, .03 - y])
    assert launch.entrance.velocity_m_s[0] == pytest.approx([vx, vz, -vy])
    assert launch.entrance.particle_id.tolist() == [17]
    assert launch.entrance.weight.tolist() == [2.5]
    with pytest.raises(ValueError, match="(?i)population"):
        replace(oa_obs, source=launch.entrance)
    from msdesign.fields.electric import UniformField
    from msdesign.fields.samples import FieldSample, FieldStatus

    drift = UniformField(FieldSample(FieldStatus.VALID, (0., 0., 0.)))
    probe = ObservationPlane("probe", launch.entrance.position_m[0]+4e-6*launch.entrance.velocity_m_s[0],
                             "mr", normal=(0., 1., 0.))
    mr_obs = tracing.trace_field(launch.entrance, drift, planes=(probe,), duration_s=5e-6,
                                 max_step_s=5e-6).observation
    assert mr_obs.particle_id.tolist() == [17]
    with pytest.raises(ValueError, match="(?i)population"):
        launch.tof_s(oa_obs)
    assert launch.tof_s(mr_obs) == pytest.approx(4e-6 + oa_obs.tof_s())
    with pytest.raises(ValueError, match="(?i)Insufficient observation coverage"):
        injection_from_oa(source, replace(oa_obs, ends=(replace(oa_obs.ends[0], complete=False),)), placement)


def test_compact_mr_injection_uses_only_axial_energy(tmp_path, monkeypatch):
    from research.compact_mr import run

    species = physics.ion(524, 1)
    vz = np.sqrt(2*species.charge_c*4000./species.mass_kg)
    source = particles.ParticleRelease(species, [17], [1.], [0.], [[0., 0., 0.]], [[100., 500., vz]])
    monkeypatch.setattr(run.archive, "release", lambda base, scale: source)
    monkeypatch.setattr(run, "load", lambda path: dict(
        reference_state=dict(velocity_m_s=[100., 500., vz], position_mm=[0., -55., 0.]),
        mirror_axial_energy_per_charge_v=4000., source_run_id="archived"))
    result = run._analytic("oa_focus", dict(base=tmp_path, scale=.6), None, {})
    assert result["axial_v"] == pytest.approx(4000.)
    assert result["entry_m"] == pytest.approx([0., -.033, 0.])


def test_seam_fields_use_only_shared_crossings_and_selected_pa_nodes(tmp_path, monkeypatch):
    import struct

    pytest.importorskip("pyarrow")
    from research.compact_mr import archive
    from research.compact_mr.compare import seam_errors, seam_planes
    from msdesign.tracing.crossings import observe_tracks
    from msdesign.tracing.motion import MotionOrigin, SampledTrack

    # One shared seam at z = 1 mm before scaling, different potentials on each side.
    region = ((0, 0, .5), (.5, 2, .5), (3, 3, 3))
    monkeypatch.setattr(archive, "GRID", [None, (*region, (1, 0, 4, 1, 2)), (*region, (1, 0, 4, 0, 1))])
    source = particles.ParticleRelease(physics.ion(524, 1), [83, 17, 91], [1]*3, [0]*3,
                                        [[0,.000375,0]]*3, [[0,0,1000]]*3)
    origin = MotionOrigin(source)
    tracks = [SampledTrack([0., 1e-6], [[0,.000375,0], [0,.000375,.001]], [[0,0,1000]]*2,
                           TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=1e-6), origin=origin)
              for pid in source.particle_id]
    obs = observe_tracks(source, tracks, seam_planes(.5), method="linear")
    with pytest.raises(ValueError, match="(?i)scal"):
        list(seam_errors(tmp_path, obs, 1.))
    (tmp_path/"0876").mkdir()
    header = struct.pack("<iidiiiiddd", -2, 1, 100000, *region[2], 1601, *region[1])
    z, y, x = np.indices((3, 3, 3))
    for i in (1, 2):
        data = np.where(x == 0, (z+y)*i, np.nan).astype("<f8")
        (tmp_path/"0876"/f"{i}.pa").write_bytes(header + data.tobytes())
    from msdesign.adapters.simion.regional import validate_region_grids

    declared = dict(path=tmp_path/"0876"/"1.pa", size=region[2], pitch=region[1])
    validate_region_grids([declared])
    with pytest.raises(ValueError, match="(?i)grid"):
        validate_region_grids([dict(declared, pitch=(.5, .5, .5))])
    report, = seam_errors(tmp_path, obs, .5)
    assert report == pytest.approx(dict(z_mm=.5, crossings=3, delta_v=1.375, delta_ez_v_m=4000.))


def test_offset_rectangular_plane_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    from research.compact_mr.compare import compare

    plane = ObservationPlane("detector", (0.5, 0.125, 0.25), "mr", normal=(0, 1, 0),
                             width_axis=(1, 0, 0), half_widths_m=(0.125, 0.0625))
    assert plane.in_aperture((0.625, 0.125, 0.3125))
    assert not plane.in_aperture((0.625, 0.125, 0.375))
    source = particles.ParticleRelease(
        species=physics.ion(100, 1), time_s=[0, 0], particle_id=[10, 11], weight=[1, 3],
        position_m=np.zeros((2, 3)), velocity_m_s=np.zeros((2, 3)),
    )
    obs = Observation((plane,), (1,), [10], [1e-6], [[0.5, 0.125, 0.25]],
                      [[0, 1, 0]], [0], [1], [1],
                      [TrackEnd(10, StopReason.PLANE, complete=True),
                       TrackEnd(11, StopReason.CONTACT, complete=True)], method="fixture", source=source)
    with pytest.raises(ValueError, match="(?i)outside aperture"):
        replace(obs, position_m=[[.625, .125, .375]])
    assert transmission(source, obs) == 0.25
    write_observations(tmp_path / "detector", source, obs)
    loaded_source, loaded_obs = read_observations(tmp_path / "detector")
    assert loaded_obs.planes == (plane,)
    assert transmission(loaded_source, loaded_obs) == 0.25

    compact = replace(plane, center_m=(.3, .075, .15), half_widths_m=(.075, .0375))
    scaled = replace(obs, planes=(compact,), position_m=obs.position_m*.6, time_s=obs.time_s*.6)
    write_observations(tmp_path / "scaled", source, scaled)
    assert compare(tmp_path / "detector", tmp_path / "scaled")["max_ratio_error"] == pytest.approx(0.)
    write_observations(tmp_path / "instant", source, replace(obs, time_s=[0.]))
    with pytest.raises(ValueError, match="(?i)positive flight"):
        compare(tmp_path / "instant", tmp_path / "scaled")
    extra = replace(scaled, particle_id=[11])
    write_observations(tmp_path / "other_id", source, extra)
    with pytest.raises(ValueError, match="(?i)order"):
        compare(tmp_path / "detector", tmp_path / "other_id")
    from msdesign.tracing.terminal import BoundaryEvent
    identified = replace(scaled.ends[1], stop_s=1e-6,
                         boundary=BoundaryEvent(1e-6, "electrode", "grid", ("A","rod")))
    write_observations(tmp_path/"other_hit", source, replace(scaled, ends=(scaled.ends[0], identified)))
    with pytest.raises(ValueError, match="(?i)boundary"):
        compare(tmp_path/"detector", tmp_path/"other_hit")
    reversed_source = source.batch([11, 10])
    reordered = replace(scaled, source=reversed_source, ends=scaled.ends[::-1])
    write_observations(tmp_path / "reordered", reversed_source, reordered)
    assert compare(tmp_path / "detector", tmp_path / "reordered")["max_ratio_error"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="(?i)population"):
        transmission(reversed_source, scaled)

    wider = replace(scaled, planes=(replace(compact, half_widths_m=(.1, .1)),))
    write_observations(tmp_path / "wider", source, wider)
    with pytest.raises(ValueError, match="(?i)aperture"):
        compare(tmp_path / "detector", tmp_path / "wider")
    for name, data in (("a", obs), ("b", scaled)):
        write_observations(tmp_path / name, source, replace(data, ends=(data.ends[0], replace(data.ends[1], complete=False))))
    with pytest.raises(ValueError, match="(?i)missing"):
        compare(tmp_path / "a", tmp_path / "b")


def test_projected_focus_uses_outward_speed():
    from msdesign.analysis.optics.focus import sample_focus
    # In a 2 mm drift both arrive at 3 us.
    for focus in sample_focus([0, .001], [1e-6, 2e-6], [1000, 2000], weights=[1, 2]):
        assert focus.distance_m == pytest.approx(.002)
    position, rms = sample_focus([0, .001], [1e-6, 2e-6], [1000, 1000], weights=[1, 1])
    assert (position.status, rms.status) == ("none", "any")
