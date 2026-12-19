"""One physical problem, multiple instances and numerical representations."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof.coaxial import coaxial_example
from msdesign.components.rf_multipole import CircularQuadrupole
from msdesign.fields.accuracy import FieldAccuracy, Refinement, Resolution
from msdesign.fields.coverage import Coverage, FieldWindow
from msdesign.geometry.curves import Arc, Line, Path
from msdesign.geometry.extent import Extent, corridor, sections
from msdesign.geometry.placement import Placement


def test_installed_bend_and_component_accuracy_follow_design():
    path = Path((Line((.01, -.02), (.01, 0.)), Arc((0., 0.), .01, 0., np.pi),
                 Line((-.01, 0.), (-.01, -.02))))
    pose = Placement([[0, 0, 1], [1, 0, 0], [0, 1, 0]], (.005, 0., 0.))
    options = dict(placement=pose, deflection_m=1e-5)
    boxes = corridor(path, radius_m=.001, **options)
    frames = list(sections(path, first_axis=(0., 0., 1.), **options))
    assert len(frames) == len(boxes)
    assert frames[-1][0] > .05
    assert np.allclose(frames[-1][2].rotation[:, 2], -frames[0][2].rotation[:, 2])
    assert np.allclose(frames[-1][2].rotation[:, 0], [1., 0., 0.])
    assert not any(b.contains(pose.position([0., 0., 0.])) for b in boxes)
    for x, y in path.segments[1].position_m(np.linspace(0., 1., 300)):
        assert any(b.contains(pose.position([x, y, .001])) for b in boxes)
    rods = CircularQuadrupole(.002, .001, 0., .01)
    def local(q):
        return q.refinements(divisions=4, fringe_m=.001)[0].placed(pose, instance="Q2")
    first = local(rods)
    smaller = local(rods.with_aperture(.001, keep="ratio"))
    assert smaller.target.spacing_m[0] == first.target.spacing_m[0]/2
    assert first.region.encloses(smaller.region)
    overall = Resolution.isotropic(.001)
    assert FieldAccuracy(overall).refinements == ()
    instrument = coaxial_example(oa_placement=pose)
    spec = instrument.accuracy(overall, oa_divisions=10, fringe_m=.0001, drift=overall, mirror_divisions=2)
    assert len(spec.refinements) == 5
    assert spec.at(pose.position([0., 0., .002]))[-1].spacing_m[0] <= .001
    assert spec.refinements[-1].region.contains(pose.position([0., 0., .05]))


def test_joint_windows_coplanar_overlap_and_anisotropy():
    domain = Extent((-1.,)*3, (1.,)*3)
    left = Extent(domain.low_m, (0., 1., 1.))
    right = Extent((0., -1., -1.), domain.high_m)
    a = FieldWindow("joint", "a", domain, domain, left, (.1,)*3)
    b = replace(a, source="b", active=right)
    coverage = Coverage(domain, (b, a))
    assert [coverage.source_at((x, 0., 0.)) for x in (-.001, 0., .001)] == ["a", "a", "b"]
    with pytest.raises(ValueError, match="不可比"):
        Coverage(domain, (a, replace(b, spacing_m=(.05, .2, .1))))
    cross = replace(b, active=Extent((-.2, -1., -1.), domain.high_m), spacing_m=(.05,)*3)
    c = Coverage(domain, (cross, a))
    assert c.source_at((-.1, 0., 0.)) == "b"
    req = Refinement(("pair", "gap"), right, Resolution((.05, .1, .2)))
    spec = FieldAccuracy(Resolution.isotropic(.1), (req,))
    assert spec.at((0.,)*3) == (Resolution((.05, .1, .1)),)
    c.require(spec)
    with pytest.raises(ValueError, match="分辨率"):
        coverage.require(spec)
    other = replace(req, target=Resolution.isotropic(.04, quantity="surface"))
    parallel = replace(spec, refinements=(other, req))
    assert len(parallel.at((0.,)*3)) == 2
    with pytest.raises(ValueError, match="表面"):
        c.require(parallel)
