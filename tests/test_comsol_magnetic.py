"""Static magnetic input and installed-coordinate checks without native actions."""

import json

import numpy as np
import pytest

from msdesign.adapters.comsol import magnetic
from msdesign.adapters.comsol.properties import write_settings
from msdesign.application.magnetics import magnetic_field, magnetic_points, save_solved_map


AIR = ((-.03,)*3, (.03,)*3)
WINDING = dict(kind="winding", r_m=(.004, .006), z_m=(-.001, .001), current_a=-1., turns=100)
MAGNET = dict(kind="permanent", r_m=(.004, .006), z_m=(.003, .005), remanence_t=.08, mu_r=1.05)
POLE = dict(kind="pole", r_m=(.007, .009), z_m=(-.003, .005), mu_r=100.)


def test_cylindrical_constraints_and_vacuum_volume(tmp_path):
    sources = (WINDING, MAGNET, POLE)
    box = ((-.002, -.002, -.007), (.002, .002, .009))
    points = magnetic_points(box, (3, 3, 4), sources=sources)
    magnetic.validate_magnetic(sources, AIR, points)
    with pytest.raises(ValueError, match="overlap"):
        magnetic.validate_magnetic((WINDING, dict(POLE, r_m=(.005, .007))), AIR, points)
    with pytest.raises(ValueError, match="interfaces"):
        magnetic.validate_magnetic(sources, AIR, [(0., -.004, .003)])
    with pytest.raises(ValueError, match="sampling box"):
        magnetic_points(((-.01,)*3, (.01,)*3), (2, 2, 2), sources=sources)
    values = points * [1., 1., -2.]
    path = tmp_path/"induction.h5"
    with pytest.raises(ValueError, match="order"):
        save_solved_map(path, points[::-1], values, sources=sources, basis="test")
    entry = save_solved_map(path, points, values, sources=sources, basis="test")
    np.testing.assert_array_equal(magnetic_field([entry]).magnetic_t.reshape(-1, 3), values)


def test_query_reuses_radial_locations_and_preserves_xyz(tmp_path, monkeypatch):
    setup = magnetic._definition((WINDING,), AIR, 1)
    write_settings(tmp_path, setup)

    def inspect(scope, program, version, *, settings, readback, **kwargs):
        assert settings["operation"] == "magnetic-read" and settings["probes"] == "0.0,0.0;0.001,0.0"
        data = dict(mesh=1, triangles=100, order=3, bounds=[0., .03, -.03, .03],
                    rz_m_Brz_T=[[0., 0., 0., .03], [.001, 0., .002, .03]])
        (tmp_path/"magnetic.json").write_text(json.dumps(data))
        return tmp_path, readback(tmp_path)

    monkeypatch.setattr(magnetic, "_run_model", inspect)
    points = [[0., -.001, 0.], [0., 0., 0.], [.001, 0., 0.], [0., -.001, 0.]]
    _, b = magnetic.read_magnetic(None, None, None, tmp_path/"magnetic.mph", points_m=points)
    np.testing.assert_allclose(b, [[0., -.002, .03], [0., 0., .03], [.002, 0., .03], [0., -.002, .03]])
