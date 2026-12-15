import re
import sys

import numpy as np
import pytest

from msdesign.adapters.simion import prepare_command
from msdesign.adapters.simion.single_reflection import project_sr
from research.oa_single_reflection_tof.run import demonstration, historical


@pytest.fixture(scope="module")
def projection():
    return project_sr(demonstration()[0])


def test_gem_represents_the_assembled_electrodes_and_open_bores(projection):
    p = projection
    assert p.nodes.shape == (137, 137, 484)
    assert p.origin_m == pytest.approx((-.034, -.034, -.007))
    header, *fills = p.gem.splitlines()
    assert header == "pa_define(137,137,484,planar,none,electrostatic,,0.5,unit=gu,surface=none)"
    nodes = np.zeros_like(p.nodes)
    for fill in fills:
        group, rect = re.fullmatch(r"e\((\d+)\) \{ fill \{ within \{ box3d\(([0-9,]+)\) \} \} \}", fill).groups()
        coords = list(map(int, rect.split(",")))
        block = nodes[tuple(slice(lo, hi+1) for lo,hi in zip(coords[:3], coords[3:], strict=True))]
        assert not block.any()
        block.fill(int(group))
    np.testing.assert_array_equal(nodes, p.nodes)

    def label(point):
        i = np.rint((np.asarray(point)-p.origin_m)/p.pitch_m).astype(int)
        return nodes[tuple(i)]

    assert label((0, 0, -.0005)) == p.groups["oa", "repeller"]
    assert label((0, 0, .0055)) == 0
    assert label((.005, 0, .0055)) == p.groups["oa", "intermediate_grid_1"]
    assert label((0, 0, .01)) == 0
    assert label((0, 0, .145)) == 0
    assert label((.017, 0, .145)) == p.groups["tof", "reflectron_stage1_ring_1"]
    assert label((.010, 0, .019)) == p.groups["tof", "common_ground"]
    assert label((.010, 0, .0185)) == 0
    assert label((.010, 0, .0205)) == 0
    assert p.open_bores["oa", "ring1"] == 2
    for ring in range(1, 4):
        assert p.open_bores["tof", f"reflectron_stage1_ring_{ring}"] == 3
    assert p.node_counts["tof", "detector"] == 591
    detector, = [plane for plane in p.planes if plane.name == "detector"]
    assert (detector.instance, detector.z_m, detector.center_m, detector.radius_m) == (
        "tof", .02, (.01, 0.), .004)
    assert set(p.ideal_groups) == {("oa", "intermediate_grid_2"), ("oa", "exit_grid"),
                                  ("tof", "reflectron_entry_grid")}


def test_absolute_pulse_edges_and_native_prepare_input(projection, tmp_path):
    p = projection
    pulse, = p.pulses
    assert (pulse.start_s, pulse.stop_s) == (2e-6, 12e-6)
    repeller = p.groups["oa", "repeller"]
    ring = p.groups["oa", "intermediate_grid_1"]
    back = p.groups["tof", "reflectron_backplate"]
    _, source = demonstration()
    for elapsed in pulse.start_s - source.time_s:
        for birth in source.time_s:
            time = birth + elapsed
            expected = 1 if pulse.start_s <= time < pulse.stop_s else 0
            volts = p.voltages_at(time)
            assert (volts[repeller], volts[ring], volts[back]) == (100*expected, 70*expected, 200)
    assert p.voltages_at(np.nextafter(pulse.start_s, -np.inf))[repeller] == 0
    assert p.voltages_at(pulse.start_s)[repeller] == 100
    assert p.voltages_at(np.nextafter(pulse.stop_s, -np.inf))[repeller] == 100
    assert p.voltages_at(pulse.stop_s)[repeller] == 0
    command = prepare_command(sys.executable, tmp_path, p.gem, electrode_voltages=pulse.voltages_v)
    assert command[1:4] == ["--nogui", "--noprompt", "lua"]
    assert (tmp_path/"geometry.gem").read_text(encoding="ascii") == p.gem
    assert f"[{repeller}]=100" in (tmp_path/"prepare_config.lua").read_text(encoding="ascii")


def test_historical_detector_conflict_remains_detectable():
    with pytest.raises(ValueError, match="tof/detector shares nodes"):
        project_sr(historical(), pitch_m=.001)
