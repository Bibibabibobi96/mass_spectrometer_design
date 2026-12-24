"""Check interior focusing against complete flights and independently derived designs."""

import numpy as np
import pytest

from msdesign.components.ion_mirror.gridded import GriddedMirror
from msdesign.components.ion_mirror.gridded.focusing import (
    grid_voltages, stage_lengths, timing_samples, turn_voltage_v, two_stage_voltages,
)
from msdesign.components.ion_mirror.reflection import reflect
from msdesign.fields.drive import PulseDrive
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.axial import energy_slowness
from msdesign.tracing import trace_axial, trace_axial_reference
from msdesign.tracing.terminal import StopReason


def particle(species, z, speed):
    return ParticleRelease(species=species, particle_id=[9], time_s=[0.], weight=[1.],
                           position_m=[[0., 0., z]], velocity_m_s=[[0., 0., speed]])


@pytest.mark.parametrize("charge", [1, -2])
@pytest.mark.parametrize("barriers, lengths", [
    ((0., 120.), (.06,)),
    ((0., 80., 120.), (.02, .014472135955)),
    ((0., 75., 800/9, 120.), (.003125, .0042824074074, .0088148148148)),
])
def test_order_and_charged_return_against_continuous_reference(barriers, lengths, charge):
    species = ion(100, charge)
    volts = 9+np.sign(charge)*np.array(barriers)
    n = len(lengths)
    result = stage_lengths(species, energy_v=100, potentials_v=volts, drift_m=.2,
                           stages_m=(None,)*n, order=n)
    assert result.status == "unique" and result.lengths_m == pytest.approx(lengths, abs=1e-12)
    mirror = GriddedMirror(stages_m=result.lengths_m)
    target = turn_voltage_v(mirror, species, energy_v=100, preceding_v=volts[:-1], drift_m=.2)
    assert target == pytest.approx(volts[-1])
    if n == 2:
        assert two_stage_voltages(mirror, species, energy_v=100, entrance_v=9,
                                  drift_m=.2) == pytest.approx(volts)
    visit = reflect(species, energy_v=100, distance_m=mirror.edges_m, potential_v=volts, order=n+1)
    external = .2*energy_slowness(species, 100, order=n+1)
    relative = (visit.round_trip_s+external)/external
    assert max(abs(relative[1:n+1])) < 2e-12 and abs(relative[n+1]) > .1
    assert visit.stage == n and visit.branch_v == pytest.approx(barriers[-2:])
    speed = np.sqrt(200*abs(species.charge_to_mass_c_kg))
    face = ObservationPlane.axial("detector", -.1)
    trace = trace_axial_reference(particle(species, -.1, speed), stop_s=50e-6,
                                  **mirror.axial_inputs(drives=mirror.static_drives(volts), upstream_m=.1, planes=(face,)))
    assert trace.turns[0].state.position_m[2] == pytest.approx(visit.turn_m, abs=1e-12)
    observed = trace.observation.select(plane=face, direction=-1).time_s[0]
    assert observed == pytest.approx(visit.round_trip_s[0]+external[0], abs=1e-16)


def test_timing_band_changes_ordering_and_stage():
    species = ion(100, 1)
    def band(volts):
        result = stage_lengths(species, energy_v=100, potentials_v=volts, drift_m=.2,
                               stages_m=(None,)*(len(volts)-1), order=len(volts)-1)
        return timing_samples(GriddedMirror(stages_m=result.lengths_m), species, potentials_v=volts,
                              nominal_v=100, energies_v=(101, 90, 85, 120, 121), drift_m=.2, tolerance_s=1e-12)
    second, third = band((0, 80, 120)), band((0, 75, 800/9, 120))
    assert not second[0].within_tolerance and third[0].within_tolerance
    assert [s.delay_s*1e12 for s in (second[0], third[0])] == pytest.approx([6.895288, .243740], abs=.000001)
    assert [s.delay_s*1e9 for s in (second[1], third[1])] == pytest.approx([-12.311505, 15.906410], abs=.000001)
    assert third[1].same_branch and not third[2].same_branch and third[2].stage == 2
    assert [s.status for s in third[-2:]] == ["end_touch", "end_reached"]
    assert all(s.delay_s is None for s in third[-2:])


def test_inverse_nonphysical_incomplete_and_branch_change():
    species = ion(100, 1)
    def design(order):
        return stage_lengths(species, energy_v=100, potentials_v=(0, 15, 120), drift_m=.2,
                             stages_m=(None, None), order=order)
    assert design(1).lengths_m is None and design(1).free_dimensions == 1
    assert design(2).status == "nonpositive" and design(2).lengths_m[0] < 0
    assert design(3).status == "inconsistent"
    mirror = GriddedMirror(stages_m=(.02, .014472135955))
    def search(nodes):
        return grid_voltages(mirror, species, energy_v=100., potentials_v=(0, None, 120),
                             turn_stage=2, drift_m=.2, samples_v=nodes,
                             tolerance_v=1e-11, slope_tolerance_s_per_v=1e-19)
    result = search([55, 76, 83, 98])
    assert result.roots_v == pytest.approx([80.])
    assert result.unbracketed_v == ((55, 76), (83, 98))
    with pytest.raises(ValueError, match="branch"):
        search([70, 105])
    with pytest.raises(ArithmeticError, match="boundary"):
        turn_voltage_v(GriddedMirror(stages_m=(np.nextafter(.05, 1.),)), species,
                       energy_v=100, preceding_v=(0.,), drift_m=.2)
    with pytest.raises(ValueError, match="beyond"):
        two_stage_voltages(GriddedMirror(stages_m=(.02, .001)), species, energy_v=100, entrance_v=0., drift_m=.2)


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_nonmonotone_revisit_from_inside_the_first_gap(tracer):
    # The three-region C1-b trajectory. Truncate only the profile for the analytical comparison.
    species = ion(100, 1)
    mirror = GriddedMirror(stages_m=(.004,)*3)
    face = ObservationPlane.axial("birth", .002)
    trace = tracer(particle(species, .002, 8400.), stop_s=4e-6,
                   **mirror.axial_inputs(drives=mirror.static_drives((0., -10., 20., 90.)), planes=(face,)))
    energy = 8400.**2/(2*species.charge_to_mass_c_kg)
    visit = reflect(species, energy_v=energy, distance_m=(0., .002, .006, .010),
                    potential_v=(-5., -10., 20., 90.), order=1)
    assert visit.stage == 3 and visit.branch_v == (25., 95.)
    assert trace.turns[0].state.position_m[2] == pytest.approx(.002+visit.turn_m, abs=1e-13)
    obs = trace.observation
    for plane, gain in zip(mirror.planes[1:], (5., -25.)):
        forward = obs.select(plane=plane, direction=1)
        back = obs.select(plane=plane, direction=-1)
        speed = np.sqrt(2*species.charge_to_mass_c_kg*(energy+gain))
        assert forward.velocity_m_s[0, 2] == pytest.approx(speed, abs=1e-7)
        assert back.velocity_m_s[0, 2] == pytest.approx(-speed, abs=1e-7)
        assert forward.time_s[0]+back.time_s[0] == pytest.approx(visit.round_trip_s[0], abs=1e-16)
    assert obs.select(plane=face, direction=-1).time_s[0] == pytest.approx(visit.round_trip_s[0], abs=1e-16)


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_mirror_switch_changes_return_to_backplate_contact(tracer):
    mirror = GriddedMirror(stages_m=(.06,))
    source = particle(ion(100, 1), -.01, 13891.)
    drives = mirror.static_drives((0., 120.))
    drives["backplate"] = PulseDrive(120., 0., 2e-6)
    result = tracer(source, stop_s=50e-6, **mirror.axial_inputs(drives=drives, upstream_m=.01))
    assert not result.turns and result.segments[-1].start_s == 2e-6
    assert result.observation.ends[0].reason is StopReason.CONTACT
    assert result.observation.ends[0].boundary.target == ("mirror", "backplate")
