import numpy as np
import pytest

from msdesign.analysis.beam import transmission
from msdesign.components.orthogonal_accelerator import focus_distance_m, three_zone
from msdesign.components.single_reflection_tof import reflectron
from msdesign.fields.drive import PulseDrive
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import particle_release
from msdesign.physics import ion
from msdesign.tracing.axial_exact import trace_axial
from msdesign.tracing.terminal import TerminalReason
from research.oa_single_reflection_tof.run import demonstration, historical


def release(z, v, *, x=0., t=0., charge=1):
    return particle_release(species=ion(100., charge), particle_id=[19], weight=[2.5],
                            time_s=[t], position_m=[[x, 0., z]], velocity_m_s=[[0., 0., v]])


def test_reflection_oracle_tangent_and_reentry():
    mirror = reflectron(drift_m=.1, stages_m=(.08,), potentials_v=(0., 160.))
    source = release(0., 13891.388135)
    tangent_z = .1 + source.velocity_m_s[0,2]**2/(2*2000*source.species.charge_to_mass_c_kg)
    tangent = ObservationPlane("touch", tangent_z)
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
    mirror = reflectron(drift_m=.1, stages_m=(.05,.05), potentials_v=(0.,100.,200.))
    species = ion(100.,1)
    source = release(0., np.sqrt(2*energy*species.charge_to_mass_c_kg))
    result = mirror.trace(source, tracer=trace_axial, stop_s=1e-4)
    if turn_zone is None:
        assert result.observation.terminal_reason == (TerminalReason.COLLISION,)
        assert result.terminal[0][2][2] == pytest.approx(.2)
        assert not len(result.observation.select(plane="detector", direction=-1).time_s)
    else:
        assert result.turns[0][3] == turn_zone


@pytest.mark.parametrize(("x", "count"), [(.01, 1), (.01001, 0)])
def test_effective_radius(x, count):
    mirror = reflectron(drift_m=.1, stages_m=(.08,), potentials_v=(0.,160.),
                        detector_radius_m=.01)
    result = mirror.trace(release(0., 13891.388135, x=x), tracer=trace_axial, stop_s=40e-6)
    assert len(result.observation.select(plane="detector", direction=-1).time_s) == count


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
    short = instrument.trace(source, tracer=trace_axial, stop_s=11e-6)
    assert short.observation.terminal_reason == (TerminalReason.DURATION,)*3
    with pytest.raises(ValueError, match="覆盖不足"):
        transmission(source, short.observation.select(plane="detector", direction=-1))
    for segment in short.segments:
        full = next(s for s in long.segments if (s.particle_id,s.start_s)==(segment.particle_id,segment.start_s))
        np.testing.assert_array_equal(full.state(segment.end_s), segment.state(segment.end_s))
    from dataclasses import replace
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


def test_historical_membership():
    assert historical().containing((.058,0.,-.0005)) == (("oa","shield_wall"),("tof","detector"))
