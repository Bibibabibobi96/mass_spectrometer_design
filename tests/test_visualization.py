"""Check the numbers underneath independent display layers without starting a GUI."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.analysis.beam.acceptance import Outcomes, acceptance_map
from msdesign.analysis.curves import histogram
from msdesign.fields.drive import StaticDrive
from msdesign.fields.multipole import MultipoleField
from msdesign.fields.query import measure
from msdesign.geometry.extent import Extent
from msdesign.geometry.material import section_points
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing.motion import MotionOrigin, SampledTrack
from msdesign.tracing.observations import Observation
from msdesign.tracing.snapshots import SampleStatus, Snapshots
from msdesign.tracing.terminal import State, StopReason, TrackEnd
from msdesign.visualization import scene, style
from msdesign.visualization.plots.spatial import Section
from msdesign.visualization.plots.series import acceptance, density, history, intervals, profile
from msdesign.visualization.selection import crossings, frame_summary, snapshot, trajectories


@pytest.fixture
def rays():
    source = ParticleRelease(ion(100, 1), [17, 107], [1., 3.], [0., 1.],
                             np.zeros((2, 3)), [[1., 0., 0.]]*2)
    t = np.array([1., 2., 2., 3., 7.])
    p = np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., 5., 0.]])
    v = np.eye(3)[[0, 0, 1, 1, 1]]
    end = TrackEnd(107, StopReason.DURATION, complete=True, last=State(t[-1], p[-1], v[-1]))
    return source, SampledTrack(t, p, v, end, origin=MotionOrigin(source, "replay"))


def test_rotated_sampling_keeps_zero_outside_and_missing_distinct():
    frame = Placement([[0,-1,0],[1,0,0],[0,0,1]], [3., 2., 0.])
    p = section_points(frame, [0., 1., 3.], [0., .5])
    model = MultipoleField(2, 2., -1., 1., StaticDrive(4.), placement=frame)
    result = measure(model, p, 0., quantity="electric_v_m", condition="rotated")
    assert result.status.tolist() == [["valid","valid","outside"]]*2
    assert np.isnan(result.values[:,2]).all() and not result.values.flags.writeable
    np.testing.assert_array_equal(result.values[0,0], [0.,0.,0.])
    np.testing.assert_array_equal(result.values[1,1], [-1.,-2.,0.])
    assert measure(model, p[0,0], 0., quantity="magnetic_t", condition="rotated").status == "missing"
    box = Extent((-1.,)*3, (1.,)*3)
    assert box.section_m(Placement(translation_m=[0.,0.,1.])).shape == (4,2)
    assert not box.section_m(Placement(translation_m=[0.,0.,1.01])).size
    n = np.ones(3)/np.sqrt(3)
    u = np.array([1.,-1.,0.])/np.sqrt(2)
    assert box.section_m(Placement(np.column_stack((u, np.cross(n,u), n)))).shape == (6,2)


def test_layers_do_not_reset_axes_or_change_other_layers(rays):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    source, track = rays
    rows = trajectories((track,), max_gap_s=1.)
    assert rows.paths == ((0,2), (2,4))
    fig = style.figure()
    ax = fig.subplots()
    v = Section(ax, Placement(), u_limits_m=(-1.,2.), v_limits_m=(-1.,6.), title="Test", unit="m")
    lines, dots = v.tracks(rows, label="Projected")
    path = v.reference([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]], label="Design orbit")
    np.testing.assert_array_equal(path.get_xydata(), [[0, 0], [1, 0], [1, 1]])
    assert path.get_linestyle() == style.LINE["ideal"]
    assert rows.isolated.tolist() == [4]
    np.testing.assert_equal(dots.get_offsets().data, [[1., 5.]])
    incomplete = replace(track, end=replace(track.end, complete=False))
    isolated = trajectories([incomplete], max_gap_s=4.)
    missing_lines, samples = v.tracks(isolated, label="Incomplete")
    assert missing_lines is None and len(samples.get_offsets()) == len(track.time_s)
    curve = history(ax, incomplete, incomplete.position_m[:, 0], label="Partial", max_gap_s=4.)
    assert curve.get_linestyle() == "None"
    field = v.scalar([0.,1.,2.], [0.,1.], [[1.,0.,0.],[0.,np.nan,1.]],
                     scale=style.Scale("V (V)", (0,1)), label="Probe")
    a, b = [v.region(Extent((-d,)*3, (d,)*3).section_m(v.frame), label=str(d), role="active")
            for d in (.5,.25)]
    a.set_visible(False)
    a.remove()
    FigureCanvasAgg(fig).draw()
    assert b.get_visible() and ax.get_xlim() == (-1.,2.) and ax.get_title(loc="left") == "Test"
    assert len(lines.get_segments()) == 2 and lines.get_zorder() > field.get_zorder()
    assert field.get_array().mask.sum() == 1
    assert field.get_clim() == (0.,1.)


def test_grid_order_boundaries_and_original_sample_identity(rays):
    pytest.importorskip("pyvista")
    axes = ([1.,2.,4.], [0.,3.], [0.,1.,4.,8.])
    values = np.arange(24.).reshape(3,2,4)
    mesh = scene.grid(axes, values, quantity="V", association="point")
    idx = mesh.find_closest_point([2.,3.,4.])
    model = MultipoleField(2, 1., -1., 1., StaticDrive(4.))
    points = np.array([[[0., 0., 0.], [1., 0., 0.]]])
    assert scene.probe_mesh(points).n_points == 2
    result = measure(model, points, 0., quantity="potential_v", condition="snapshot")
    key = rays[1].origin.sample_key(rays[1].particle_id)
    layer = scene.probe_mesh(points, readings=replace(result, sample_key=key))
    assert tuple(layer.user_dict["sample_key"]) == key
    assert layer["status"].tolist() == ["valid", "outside"]
    assert layer.user_dict["condition"] == "snapshot"
    layer["potential_v"][0] = 17.
    assert result.values[0, 0] == 0.
    with pytest.raises(ValueError):
        scene.probe_mesh(points[:, ::-1], readings=result)
    assert mesh["V"][idx] == values[1,1,2]
    assert scene.isosurface(mesh, quantity="V", levels=[10.]).n_cells > 0
    missing = scene.grid(axes, np.ma.masked_array(values, mask=True), quantity="V", association="point")
    assert scene.isosurface(missing, quantity="V", levels=[10.]).n_cells == 0
    face = scene.surface(("electrode group", "rod"), np.eye(3), [[0,1,2]])
    assert face.copy(deep=False).user_dict["instance"] == "electrode group"
    with pytest.raises(ValueError):
        scene.grid(axes, values, quantity="V", association="cell")
    mesh.point_data["V"][0] = 7.
    assert values[0,0,0] == 0.
    source, track = rays
    frames = Snapshots(source, [1.5], source.particle_id, np.zeros((1, 2, 3)),
                       origin=track.origin, interpolated=[[False, True]])
    subset = snapshot(frames, 1.5).points([1, 0])
    frame = scene.trajectory_mesh(subset)
    assert scene.pick_sample(frame, 0, subset).evaluation == "interpolated"
    assert scene.pick_sample(frame, 1, subset).evaluation == "recorded"
    with pytest.raises(ValueError, match="original sample"):
        scene.pick_sample(frame, 0, replace(subset, interpolated=None))
    rows = trajectories([track], max_gap_s=1.)
    motion = scene.trajectory_mesh(rows)
    orbit = scene.reference_mesh(np.eye(3))
    np.testing.assert_array_equal(orbit.lines, [3, 0, 1, 2])
    assert not orbit.point_data and not orbit.n_verts
    np.testing.assert_array_equal(motion.verts, [1,4])
    np.testing.assert_array_equal(motion.lines, [2,0,1,2,2,3])
    assert scene.pick_sample(motion, 2, rows) == rows.pick(2)
    stale = trajectories([replace(track, origin=MotionOrigin(source, "trial-α"))], max_gap_s=1.)
    partial = trajectories([replace(track, end=replace(track.end, complete=False))], max_gap_s=4.)
    cloud = scene.trajectory_mesh(partial)
    assert not cloud.n_lines and cloud.n_verts == len(track.time_s)
    with pytest.raises(ValueError, match="original sample"):
        scene.pick_sample(motion, 2, stale)
    assert rows.pick(2).sample == 2 and rows.pick(2).particle_id == 107
    motion.points[2] += 1.
    with pytest.raises(ValueError, match="original sample"):
        scene.pick_sample(motion, 2, rows)
    np.testing.assert_array_equal(track.position_m[2], [1.,0.,0.])


def test_linked_selection_is_by_trial_birth_and_id_even_when_a_frame_is_empty(rays):
    source, track = rays
    absent = [np.nan]*3
    frames = Snapshots(source, [0., 1., 2.], [107, 17],
                       [[absent, [0.,0.,0.]], [[0.,0.,0.], absent], [absent, absent]],
                       origin=MotionOrigin(source, "flight"))
    assert frame_summary(frames, 2.) == "Missing 2"
    with pytest.raises(ValueError, match="producer"):
        snapshot(replace(frames, origin=None), 1.)
    assert frames.status[0,0] == SampleStatus.NOT_BORN and frames.status[1,1] == SampleStatus.MISSING
    current = snapshot(frames, 1.)
    picked = current.pick(0)
    assert picked.particle_id == 107 and not current.position_m.flags.writeable
    assert not snapshot(frames, 1., particle_ids=[17]).particle_id.size
    assert not snapshot(frames, 2.).matching(picked).size
    with pytest.raises(ValueError, match="recorded frame"):
        snapshot(frames, 1.5)
    other = trajectories([track], max_gap_s=1.)
    with pytest.raises(ValueError, match="unpaired"):
        other.matching(picked)
    assert len(other.matching(picked, paired=True)) == 5
    with pytest.raises(ValueError, match="population"):
        other.matching(picked._replace(population="elsewhere"), paired=True)
    with pytest.raises(ValueError, match="boolean"):
        other.matching(picked, paired="false")
    plane = ObservationPlane.axial("exit", 0., "A")
    visits = [(107, t, (0.,)*3, (0., 0., sign), 0, sign, n)
              for t, sign, n in [(1., 1, 1), (2., -1, 1), (3., 1, 2)]]
    ends = [TrackEnd(pid, StopReason.DURATION, complete=True) for pid in source.particle_id]
    obs = Observation.from_crossings(source, [plane], visits, ends, method="reference", origin=frames.origin)
    outward = crossings(obs, plane=plane.key, direction=1)
    returning = crossings(obs, plane=plane, direction=-1)
    assert returning.pick(0).event != outward.pick(0).event
    assert outward.pick(1).sample == 2 and outward.pick(1).time_s == 3.
    selected = obs.select(plane=plane, direction=1, crossing=2)
    assert outward.points([1]).pick(0) == crossings(selected, plane=plane, direction=1, crossing=2).pick(0)
    with pytest.raises(ValueError, match="Reselect"):
        crossings(selected, plane=plane, direction=-1)
    assert not other.points([0,2,4]).paths
    sparse = trajectories([track], max_gap_s=1., point_stride=100)
    assert not sparse.paths and list(sparse.sample) == [0,1,2,3,4]
    with pytest.raises(ValueError, match="producer"):
        trajectories([replace(track, origin=None)], max_gap_s=1.)
    with pytest.raises(ValueError, match="(?i)trial"):
        trajectories([track, replace(track, origin=frames.origin)], max_gap_s=1.)
    with pytest.raises(ValueError, match="(?i)birth population"):
        Snapshots.from_tracks(source.shifted(position_m=(.001, 0., 0.)), [track], [1.])


def test_history_and_weighted_layers_keep_clock_integrals_and_sparse_membership(rays):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    source, track = rays
    fig = style.figure()
    a, b, c = fig.subplots(1, 3)
    path = history(a, track, track.position_m[:,0], label="Position",
                   unit="ms", origin_s=1., max_gap_s=1.)
    np.testing.assert_equal(path.get_xdata(), [0.,1000.,np.nan,1000.,2000.,np.nan,6000.])
    gates = intervals(a, [[1., 2.], [1., 1.]], [1., 2.], factor=1000., label="Gate")
    assert gates.get_picker()
    np.testing.assert_equal(gates.get_segments(), [[[1000, 1], [2000, 1]], [[1000, 2], [1000, 2]]])
    result = histogram(source.time_s, weights=source.weight, edges=[0.,.5,2.])
    data = profile(b, result, factor=1000., label="Weight per ms").get_data()
    assert np.dot(data.values, np.diff(data.edges)) == pytest.approx(result.sample.weight)
    outcomes = Outcomes(source=source, passed_ids=[107], failed_ids=[], pending_ids=[17], missing_ids=[])
    cells = acceptance_map(outcomes, [[.5,2.],[1.5,.1]], particle_ids=[107,17],
                           edges=([0.,1.,2.],[0.,.5,3.]), sample_weights=[3.,1.])
    layer = acceptance(c, cells, bound="lower", label="Lower bound", scale=style.Scale("P", (0.,1.)))
    assert len(layer.get_paths()) == 2 and list(layer.get_array()) == [1.,0.]
    assert source.particle_id[cells.sample_cells == 0].tolist() == [107]
    tiles = density(c, [0.,1.,2.], [0.,1.], [[1.],[np.nan]],
                    scale=style.Scale("Weight", (0.,1.), "density"), label="Density")
    assert tiles.get_array().shape == (1, 2) and tiles.get_array().mask[0,1]
    FigureCanvasAgg(fig).draw()
