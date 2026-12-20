"""Check the numbers underneath independent display layers without starting a GUI."""

import numpy as np
import pytest

from msdesign.fields.drive import StaticDrive
from msdesign.fields.multipole import MultipoleField
from msdesign.fields.query import sample_vectors
from msdesign.geometry.extent import Extent
from msdesign.geometry.material import section_points
from msdesign.geometry.placement import Placement
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing.motion import SampledTrack
from msdesign.tracing.terminal import State, StopReason, TrackEnd
from msdesign.visualization import scene, style
from msdesign.visualization.plots.spatial import Section
from msdesign.visualization.selection import trajectories


@pytest.fixture
def rays():
    source = ParticleRelease(ion(100, 1), [17, 107], [1., 3.], [0., 1.],
                             np.zeros((2, 3)), [[1., 0., 0.]]*2)
    t = np.array([1., 2., 2., 3., 7.])
    p = np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., 5., 0.]])
    v = np.eye(3)[[0, 0, 1, 1, 1]]
    end = TrackEnd(107, StopReason.DURATION, complete=True, last=State(t[-1], p[-1], v[-1]))
    return source, SampledTrack(t, p, v, end)


def test_rotated_sampling_keeps_zero_outside_and_missing_distinct():
    frame = Placement([[0,-1,0],[1,0,0],[0,0,1]], [3., 2., 0.])
    p = section_points(frame, [0., 1., 3.], [0., .5])
    model = MultipoleField(2, 2., -1., 1., StaticDrive(4.), placement=frame)
    result = sample_vectors(model, p, 0., quantity="electric_v_m")
    assert result.status.tolist() == [["valid","valid","outside"]]*2
    assert np.isnan(result.values[:,2]).all() and not result.values.flags.writeable
    np.testing.assert_array_equal(result.values[0,0], [0.,0.,0.])
    np.testing.assert_array_equal(result.values[1,1], [-1.,-2.,0.])
    assert sample_vectors(model, p[0,0], 0., quantity="magnetic_t").status == "missing"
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
    rows = trajectories("first", source, (track,), max_gap_s=1.)
    assert rows.paths == ((0,2), (2,4))
    fig = style.figure()
    ax = fig.subplots()
    v = Section(ax, Placement(), u_limits_m=(-1.,2.), v_limits_m=(-1.,6.), title="Test", unit="m")
    lines = v.tracks(rows, label="Projected")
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
    assert mesh["V"][idx] == values[1,1,2]
    assert scene.isosurface(mesh, quantity="V", levels=[10.]).n_cells > 0
    with pytest.raises(ValueError):
        scene.grid(axes, values, quantity="V", association="cell")
    mesh.point_data["V"][0] = 7.
    assert values[0,0,0] == 0.
    source, track = rays
    rows = trajectories("first", source, [track], max_gap_s=1.)
    motion = scene.trajectory_mesh(rows)
    np.testing.assert_array_equal(motion.lines, [2,0,1,2,2,3])
    assert scene.pick_sample(motion, 2, rows) == rows.pick(2)
    assert rows.pick(2).sample == 2 and rows.pick(2).particle_id == 107
    motion.points[2] += 1.
    with pytest.raises(ValueError, match="original sample"):
        scene.pick_sample(motion, 2, rows)
    np.testing.assert_array_equal(track.position_m[2], [1.,0.,0.])
