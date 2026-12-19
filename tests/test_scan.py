"""Independent design evaluations and evidence-based comparisons."""

import numpy as np
import pytest

from msdesign.components.rf_multipole import CircularQuadrupole
from msdesign.compute.scan import combinations, levels, scan, stratified


def test_scan_positions_and_independent_geometry():
    rods = CircularQuadrupole(.004, .004592, 0., .02)
    radii = levels(.004, .005, 2, spacing="linear")
    rules = ("rod_radius", "ratio")
    paired = tuple(combinations(radii, rules, mode="paired"))
    assert len(tuple(combinations(radii, rules, mode="product"))) == 4
    with pytest.raises(ValueError, match="长度"):
        combinations(radii, iter(["ratio"]), mode="paired")
    with pytest.raises(ValueError):
        levels(True, 1, 2, spacing="linear")
    assert levels(1, 100, 3, spacing="log") == pytest.approx((1, 10, 100))
    calls = []

    def measure(case, *, fresh):
        calls.append((case, fresh))
        return case.rod_centers_xy_m

    def build(request):
        return rods.with_aperture(request[0], keep=request[1])

    requests = (*paired, (.005, rules[0]), (.004, rules[1]), *paired)
    rows = list(scan(requests, measure, resolve=build, fresh_at=[4]))
    assert [r.reused_from for r in rows] == [None, None, None, 0, None, 1]
    assert [f for _, f in calls] == [False, False, False, True]
    assert rows[1].effective.rod_radius_m == pytest.approx(.005740)
    assert rows[2].effective.rod_radius_m == rods.rod_radius_m == .004592
    assert rows[0].result is rows[3].result and rows[4].result is not rows[0].result
    reverse = list(scan(reversed(requests), measure, resolve=build, reuse=False))
    assert [r.result for r in reversed(reverse)] == [r.result for r in rows]
    with pytest.raises(ValueError):
        list(scan(paired, measure, fresh_at=[2]))
    assert len(calls) == 10


def test_strata_are_paired_and_reproducible():
    def sample():
        return np.array(list(stratified([(1, 2), (1, 2)], 8, seed=524)))
    np.testing.assert_array_equal(sample(), sample())
    np.testing.assert_array_equal(np.sort(((sample()-1)*8).astype(int), axis=0),
                                  np.repeat(np.arange(8)[:, None], 2, axis=1))
