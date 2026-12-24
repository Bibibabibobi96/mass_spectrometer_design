"""Occupancy trigger and capture and extraction criteria."""

from typing import NamedTuple

import numpy as np

from ...analysis.beam.comparison import compare_members
from ...analysis.beam.population import occupancy
from ...analysis.statistics import Tally, tally
from ...fields.timing import Action, Control, Trigger
from ...physics.quantities import array64, immutable, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C


def quench_candidates(region, *, window_s, instance, minimum_fraction=None, timing=None, rf=None,
                      latency_s=0.):
    """Earliest peak, or every positive sample above a specified fraction of the peak."""
    latency = real64(latency_s)
    if latency < 0:
        raise ValueError("Negative hardware latency")
    channel = (instance, "lp_primary")
    if timing is None or timing.oscillator is None:
        if rf is not None:
            raise ValueError("Carrier only used for phase or cycle timing")
    elif timing.oscillator != channel or rf is None:
        raise ValueError("Specify the primary oscillator for this instance")
    if minimum_fraction is not None and not 0 <= real64(minimum_fraction) <= 1:
        raise ValueError("Peak fraction must be in [0,1]")
    peaks = region.peak_times_s(window_s)
    if not len(peaks):
        return (), peaks
    t = region.time_s
    last = t[t <= window_s[1]][-1]
    chosen = peaks[:1]
    if minimum_fraction is not None:
        minimum = float(minimum_fraction)*region.weights[t.searchsorted(peaks[0])]
        chosen = t[(t >= window_s[0]) & (t <= last) & (region.weights > 0) & (region.weights >= minimum)]
    controls = []
    for when in chosen:
        time = when if timing is None else timing.after(when, {channel: rf})
        if latency and time+latency <= time:
            raise ValueError("Clock cannot resolve hardware latency")
        controls.append(Control(Trigger("retrospective", when, last), (Action(channel, time, time+latency),)))
    return tuple(controls), peaks


def retained_ids(region, *, start_s, stop_s):
    """Present at every supplied sample on a closed hold interval, not continuous residence."""
    t = region.time_s
    start, stop = map(real64, (start_s, stop_s))
    i, j = t.searchsorted([start, stop])
    if start >= stop or j >= len(t) or t[i] != start or t[j] != stop:
        raise ValueError("Hold interval requires two recorded endpoints")
    if not np.isfinite(region.weights[i:j+1]).all():
        raise ValueError("Missing samples during storage")
    return immutable(region.particle_ids[region.inside[i:j+1].all(axis=0)])


def occupancy_trigger(snapshots, *, window_s, capture_mask):
    """Pick earliest maximal positive weighted occupancy on a complete candidate grid."""
    region = occupancy(snapshots, mask=capture_mask)
    peaks = region.peak_times_s(window_s)
    trigger = float(peaks[0]) if peaks.size else None
    return trigger, region


class CaptureOutcomes(NamedTuple):
    population: Tally
    captured: Tally
    extracted: Tally
    both: Tally

    @property
    def capture_fraction(self):
        return self.captured.weight_ratio_to(self.population)

    @property
    def extraction_fraction(self):
        return self.extracted.weight_ratio_to(self.population)

    @property
    def conditional_extraction_fraction(self):
        return self.both.weight_ratio_to(self.captured)


def outcomes(source, *, captured_ids, extracted_ids, capture_axial_m=None, hp_interval_m=None) -> CaptureOutcomes:
    """Count capture and extraction from the original release.

    With positions, keep capture events in the closed HP interval. When both
    position inputs are omitted, captured_ids must already meet that condition.
    """
    source.require_population()
    if capture_axial_m is not None or hp_interval_m is not None:
        captured = source.rows_for(captured_ids, coverage="subset")
        axial = array64(capture_axial_m)
        if axial.shape != captured.shape or hp_interval_m is None:
            raise ValueError("HP capture requires finite axial coordinates and bounds")
        start, end = vector(hp_interval_m, 2)
        if start >= end:
            raise ValueError("Invalid HP axial bounds")
        captured_ids = source.particle_id[captured[(start <= axial) & (axial <= end)]]
    groups = compare_members(source, left_ids=captured_ids, right_ids=extracted_ids)
    return CaptureOutcomes(groups.population, groups.left, groups.right, tally(groups.weights))


def functional_checks(metrics, acceptance, *, hp_mean_energy_j, axial_sigma_m, extraction_energy_j,
                      pre_extraction_axial_m=None, lp_interval_m=None):
    """Evaluate six conditions. Capture IDs must have passed the closed HP interval."""
    hp_mean_energy_j, axial_sigma_m, extraction_energy_j = (
        None if v is None else real64(v) for v in (hp_mean_energy_j, axial_sigma_m, extraction_energy_j))
    if any(v is not None and v < 0 for v in (hp_mean_energy_j, axial_sigma_m, extraction_energy_j)):
        raise ValueError("Energy and standard deviation must be finite and nonnegative")
    lp_occupation = None
    if pre_extraction_axial_m is not None:
        axial = array64(pre_extraction_axial_m)
        if axial.ndim != 1 or lp_interval_m is None:
            raise ValueError("LP occupancy requires finite local axial coordinates and bounds")
        start, end = vector(lp_interval_m, 2)
        if start >= end:
            raise ValueError("Invalid LP axial bounds")
        lp_occupation = bool(axial.size and np.all((start < axial) & (axial < end)))
    capture, extraction = metrics.capture_fraction, metrics.extraction_fraction
    return {
        "capture": None if capture is None else capture >= acceptance["minimum_capture_fraction"],
        "extraction": None if extraction is None else extraction >= acceptance["minimum_extraction_fraction"],
        "hp_energy": None if hp_mean_energy_j is None else
        hp_mean_energy_j <= acceptance["max_hp_mean_kinetic_energy_ev"] * ELEMENTARY_CHARGE_C,
        "axial_sigma": None if axial_sigma_m is None else
        axial_sigma_m <= acceptance["max_pre_extraction_axial_sigma_mm"] / 1000,
        "lp_occupation": lp_occupation,
        "extraction_energy": None if extraction_energy_j is None else
        acceptance["minimum_extraction_mean_energy_ev"] * ELEMENTARY_CHARGE_C
        <= extraction_energy_j <= acceptance["maximum_extraction_mean_energy_ev"] * ELEMENTARY_CHARGE_C,
    }
