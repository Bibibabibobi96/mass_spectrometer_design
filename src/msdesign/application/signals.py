"""Offline detection, readout and analysis of an existing motion or experimental record."""

from contextlib import closing
import csv
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..analysis.detection.incidents import Incidents
from ..analysis.detection.response import linear_response
from ..analysis.spectra import formation, peaks, processing
from ..analysis.spectra.calibration import Calibration, Reference, equivalent_resolution
from ..measurement.acquisition import Digitizer, Discriminator, Origin, ReadoutGroup, TimeCodes, Timer
from ..measurement.electronics import double_exponential, pulses
from ..measurement.readout import digitize, discriminate, integrate, record
from ..measurement.response import ResponseScope
from ..measurement.signals import Events, Impulse, Waveform
from ..measurement.spectra import MASS, THOMSON, BinnedSpectrum, CentroidSpectrum, SampledSpectrum
from ..physics.quantities import Axis, integer, real64, uniform_step
from ..physics.time import SampleClock
from ..tracing.terminal import StopReason


@dataclass(frozen=True)
class Detector:
    """A single independent output. One fixed charge per incident in counting mode."""
    mode: str = "off"
    channel: str = "anode"
    delay_s: float = 0.
    charge_c: float = 1.e-13
    efficiency: float = 1.
    gain_v_c: float = 1.e12
    rise_s: float = 1.e-9
    decay_s: float = 5.e-9
    support_s: float = 50.e-9
    sample_s: float = 2.5e-10
    threshold_v: float = .025
    reset_v: float = .01
    dead_s: float = 5.e-9
    extending: bool = False
    tick_s: float = 1.e-9
    trigger_s: float = 0.
    first_tick: int | None = None
    stop_tick: int | None = None
    bits: int = 12
    lower_v: float = -.1
    upper_v: float = 1.
    aperture_s: float = 0.

    def __post_init__(self):
        if self.mode not in ("off", "counts", "adc", "expectation") or not self.channel.strip():
            raise ValueError("Select a readout mode and enter a channel name")
        if self.mode in ("counts", "adc") and self.efficiency != 1.:
            raise ValueError("Counting requires individual pulses. Use expectation for fractional efficiency.")

    def require_weights(self, kind, weights):
        if kind != "count":
            raise ValueError("Detector response requires physical count weights, not relative or importance weights")
        if self.mode != "expectation" and np.any(np.asarray(weights) != 1.):
            raise ValueError("Use expectation for weighted counts. Hardware readout requires individual particles.")


def check_readout(study):
    """Check the selected source before paying for motion, including a replay preflight."""
    detector = Detector(**study.analysis)
    if detector.mode != "off":
        source = study.source
        weights = [row[1] for row in source.rows] if source.shape == "table" else source.weight
        detector.require_weights(source.weight_kind, weights)


def analyze(result, study, *, observation, plane, direction):
    """Use all directed crossings in the recorded flight, including repeated visits."""
    d = Detector(**study.analysis)
    if d.mode == "off":
        return {}
    return acquire(d, observation, plane, direction, study.duration_s)


def acquire(d, observation, plane, direction, duration_s):
    """Apply one detector to the complete motion record, including visits before the readout gate."""
    observation.require_recorded_window()
    start = float(min(observation.source.time_s))
    end = start + real64(duration_s)
    for stop in observation.ends:
        if stop.reason in (StopReason.UNKNOWN, StopReason.SOLVER_FAILURE) or (
                stop.reason not in (StopReason.CONTACT, StopReason.DOMAIN_EXIT)
                and stop.loss is None and (stop.stop_s is None or stop.stop_s < end)):
            raise ValueError("Incomplete flight history for the requested acquisition")
    hits = Incidents(observation=observation, plane=plane, direction=direction, gate_s=(start, end),
                     end_on=(StopReason.CONTACT, StopReason.DOMAIN_EXIT))
    if hits.outcomes.missing_ids.size or hits.outcomes.pending_ids.size:
        raise ValueError("Readout requires complete observation histories")
    d.require_weights(hits.source.weight_kind, hits.source.weight)
    who = hits.plane.instance
    channel = (who, d.channel)
    evidence = "Ideal directed crossing response"
    response = ResponseScope("incident", "charge", ((who, "conversion"),), hits.plane.name, evidence)
    converted = linear_response(hits, response=response, efficiency=d.efficiency, delay_s=d.delay_s,
                                jitter_s=0., window_s=(start, end), gates_s=None)
    if d.mode == "expectation":
        events = converted.expected_charge(channel, d.charge_c)
    else:
        events = Events(channel, np.sort(converted.candidate_s), np.full(len(hits.rows), real64(d.charge_c)),
                        response=(response,))
    clock = SampleClock(start, d.sample_s)
    n = clock.tick_at(end)
    support = int(np.ceil(real64(d.support_s)/clock.period_s))
    if not 1 <= n <= 2_000_000 or not 1 <= support <= 2_000_000:
        raise ValueError("Choose a sample period giving 1 to 2,000,000 intervals per trace and impulse")
    lag = np.linspace(0., d.support_s, support+1)
    shape = double_exponential(lag, rise_s=d.rise_s, decay_s=d.decay_s)
    impulse = Impulse.normalized(lag, shape, mode="peak", scale=d.gain_v_c, unit="V/C",
                                 scope=ResponseScope("charge", "voltage", ((who, "shaping"),),
                                                     hits.plane.name, "Finite double exponential"))
    wave = pulses(events, impulse, clock.times(0, n+1))
    source = (observation.origin and observation.origin.trial) or str(uuid4())
    info = dict(source=source, channel=channel, plane=hits.plane.name, direction=int(direction),
                birth_digest=hits.source.birth_digest,
                polarity=int(np.sign(hits.source.species.charge_c)), detector=asdict(d), scope=wave.scope)
    data = dict(signal_s=wave.time_s, signal_v=wave.values, signal_info=info,
                incident_id=hits.particle_id, incident_s=hits.time_s,
                incident_crossing=observation.crossing[hits.rows],
                metrics={"incidents": len(hits.rows), "signal_peak_v": float(wave.values.max())})
    return data if d.mode == "expectation" else reread(data, d)


def reread(data, detector):
    """Reprocess the full voltage history. Restrict the displayed gate after dead time."""
    return _readout((data,), detector)[0]


def saved_settings(data):
    """Recover independent settings from the recorded chain without inventing a second timer input."""
    info = data["signal_info"]
    settings = dict(info.get("detector", {}), channel=info["channel"][1])
    if "timer" in info:
        settings.update({k: v for k, v in info["timer"].items() if k in Detector.__dataclass_fields__})
        settings.update(mode="adc" if "signal_codes" in data else "counts",
                        first_tick=info["first_tick"], stop_tick=info["stop_tick"])
    elif "detector" not in info:
        raise ValueError("The voltage has no saved detector settings")
    return settings


def shared_timer(first, second, detector, *, priority=None):
    """Two synchronous full inputs sharing one timer. Supply physical channel order for ties."""
    if detector.mode != "counts":
        raise ValueError("Choose individual pulses and timer for competition")
    a, b = first["signal_info"], second["signal_info"]
    if a["source"] == b["source"] and a["channel"][0] == b["channel"][0] == "external":
        raise ValueError("A single voltage file cannot supply both inputs")
    return _readout((first, second), detector, priority=priority)


def _voltage(data, detector):
    info = data["signal_info"]
    if info["scope"] != "hardware" or detector.mode not in ("adc", "counts"):
        raise ValueError("Hardware readout requires full individual pulses, never expected or selected voltages")
    wave = Waveform(tuple(info["channel"]), data["signal_s"], data["signal_v"], "V")
    gap = detector.sample_s
    if "detector" in info:
        # A generated clock with a nonzero epoch rounds both the product and the sum.
        period = info["detector"]["sample_s"]
        uniform_step(wave.time_s, period=period)
        if gap >= period:
            gap = max(gap, float(np.max(np.diff(wave.time_s))))
    return wave, gap


def _readout(inputs, d, *, priority=None):
    records = [_voltage(item, d) for item in inputs]
    wave, gap = records[0]
    clock = SampleClock(d.trigger_s, d.tick_s)
    first, last = wave.time_s[0], wave.time_s[-1]
    if any((v.time_s[0], v.time_s[-1]) != (first, last) for v, _ in records):
        raise ValueError("Both timer inputs require the same full experiment window")
    if d.mode == "adc":
        setting = Digitizer(clock, d.aperture_s, d.lower_v, d.upper_v, d.bits)
        first, last = first + setting.aperture_s/2, last - setting.aperture_s/2
    start = clock.tick_at(first)
    if clock.epoch_s + start*clock.period_s < first:
        start += 1
    stop = clock.tick_at(last) + int(d.mode == "adc")
    lo = start if d.first_tick is None else integer(d.first_tick)
    hi = stop if d.stop_tick is None else integer(d.stop_tick)
    if not start <= lo < hi <= stop:
        raise ValueError(f"Select whole timer ticks inside [{start}, {stop})")
    settings = dict(sample_s=d.sample_s, trigger_s=d.trigger_s, tick_s=d.tick_s)

    def output(data, **new):
        result = {k: v for k, v in data.items() if k not in ("signal_ticks", "signal_codes", "signal_clipped")}
        result["metrics"] = {k: v for k, v in data.get("metrics", {}).items()
                             if k not in ("recorded_count", "dead_losses", "independent_count")}
        result["signal_info"] = dict(data["signal_info"], timer=settings, first_tick=lo, stop_tick=hi)
        return dict(result, **new)

    if d.mode == "adc":
        if hi-lo > 2_000_000:
            raise ValueError("Select at most 2,000,000 ADC samples per record")
        settings.update(lower_v=d.lower_v, upper_v=d.upper_v, bits=d.bits, aperture_s=d.aperture_s)
        adc = digitize(wave, setting, first=lo, count=hi-lo, max_gap_s=gap)
        return (output(inputs[0], signal_codes=adc.codes.values,
                       signal_clipped=np.flatnonzero(abs(adc.overrange) == 1)),)
    levels = Discriminator(d.threshold_v, d.reset_v, polarity=1 if d.threshold_v > d.reset_v else -1)
    edges = [discriminate(v, levels, max_gap_s=gap, state=None)[0] for v, gap in records]
    timer = Timer(clock, d.dead_s, d.extending)
    group = ReadoutGroup((wave.channel[0], "timer"), tuple(e.channel for e in edges))
    timing = record(group, edges, timer, state=None, priority=priority)
    settings.update(threshold_v=d.threshold_v, reset_v=d.reset_v, dead_s=d.dead_s, extending=d.extending)
    if len(inputs) > 1:
        settings.update(inputs=group.inputs, priority=timing.state.priority,
                        sources=tuple(item["signal_info"]["source"] for item in inputs))
    results = []
    for data, edge in zip(inputs, edges, strict=True):
        origin = Origin(data["signal_info"]["source"], "time codes", edge.channel)
        ticks = timing.observed(origin, start=clock.tick_at(first), stop=stop+1).ticks
        result = output(data, signal_ticks=ticks[(ticks >= lo) & (ticks < hi)])
        result["metrics"].update(recorded_count=len(result["signal_ticks"]),
                                 dead_losses=sum(c == edge.channel for c, _, _ in timing.losses))
        if len(inputs) > 1:
            single = record(ReadoutGroup(group.name, (edge.channel,)), (edge,), timer, state=None)
            result["metrics"]["independent_count"] = int(np.count_nonzero((single.ticks >= lo) & (single.ticks < hi)))
        results.append(result)
    return tuple(results)


def waveform(data, *, triggered=False):
    """Return the analog observation or labelled linear expectation, never simulated truth rows."""
    info = data["signal_info"]
    origin = Origin(info["source"], "voltage", tuple(info["channel"]))
    if info["scope"] == "expectation":
        if triggered:
            raise ValueError("Expected voltage has no hardware trigger")
        return SampledSpectrum(Axis("time", "s"), data["signal_s"], data["signal_v"], "V", "sample",
                               (origin,), condition="expected voltage")
    wave = Waveform(origin.channel, data["signal_s"], data["signal_v"], "V", scope=info["scope"])
    if triggered:
        if "timer" not in info:
            raise ValueError("Choose a trigger and reprocess the voltage in Detection first")
        return formation.sampled(wave, origin, reference="trigger", polarity=info.get("polarity"),
                                 trigger_s=info["timer"]["trigger_s"])
    return formation.sampled(wave, origin, reference="experiment", polarity=info.get("polarity"))


def spectrum(data, *, bin_ticks=1):
    """Form a spectrum from measured codes or return an unprocessed analog observation."""
    if "signal_ticks" not in data and "signal_codes" not in data:
        return waveform(data)
    info = data["signal_info"]
    clock = SampleClock(info["timer"]["trigger_s"], info["timer"]["tick_s"])
    if "signal_codes" in data:
        origin = Origin(info["source"], "ADC", tuple(info["channel"]))
        centers = clock.times(info["first_tick"], info["stop_tick"]-info["first_tick"])
        trace = Waveform(origin.channel, centers, data["signal_codes"], "code", info["timer"]["aperture_s"])
        return formation.sampled(trace, origin, reference="trigger", condition=origin.source,
                                 polarity=info.get("polarity"), trigger_s=clock.epoch_s,
                                 flags=(("clipped", data.get("signal_clipped", ())),))
    origin = Origin(info["source"], "time codes", tuple(info["channel"]))
    codes = TimeCodes(origin, clock, data["signal_ticks"], info["first_tick"], info["stop_tick"])
    step = integer(bin_ticks)
    if step < 1 or codes.stop-codes.start > step*2_000_000:
        raise ValueError("Choose a positive number of ticks per bin for at most 2,000,000 bins")
    edges = (*range(codes.start, codes.stop, step), codes.stop)
    return formation.counts(codes, edges, origin_tick=0, reference="trigger", condition=origin.source,
                            polarity=info.get("polarity"))


CROSSING_FIELDS = frozenset((
    "event_complete", "duration_s", "method", "birth_id", "birth_digest", "birth_time_s",
    "birth_position_m", "birth_velocity_m_s", "mass_kg", "charge_c", "species_name",
    "state_kind", "weight", "weight_kind", "weight_basis", "cohort", "hit_plane",
    "event_id", "event_time_s", "event_position_m", "event_velocity_m_s", "event_direction",
    "event_crossing", "end_time_s", "end_reason", "end_loss"))


def open_signal(path, *, crossings=False):
    """Reopen the acquisition without reading trajectory or field arrays."""
    from ..store.codecs.report import read_report
    columns = {"signal_s", "signal_v", "signal_info", "signal_ticks", "signal_codes", "signal_clipped",
               "metrics", "retained_index"}
    if crossings:
        columns.update(CROSSING_FIELDS, ("motion_trial",))
    data = read_report(path, columns)
    if "signal_info" not in data and not (crossings and "event_id" in data):
        raise ValueError("This report contains no detector acquisition")
    return data


def export_signal(path, data):
    """A portable acquisition copy. Keep the raw voltage available for later replay."""
    from ..store.codecs.report import write_report
    report = {key: value for key, value in data.items() if key.startswith("signal_")}
    if data.get("retained_index") is not None:
        report["signal_info"] = dict(report["signal_info"], candidate_index=data["retained_index"])
    report["metrics"] = {key: val for key, val in data.get("metrics", {}).items() if key in
                         ("incidents", "signal_peak_v", "dead_losses", "independent_count", "recorded_count")}
    write_report(path, report)


def export_spectrum(path, profile):
    """Export a supported MS1 acquisition or the displayed numeric columns only."""
    path = Path(path)
    if profile.unit == "code" and profile.flags:
        raise ValueError("Save the acquisition in Detection to preserve ADC clipping flags")
    if path.suffix.lower() == ".mzml":
        from ..adapters.mzml.writer import write_spectra
        write_spectra(path, [profile], run="MSDesign")
        return
    if path.suffix.lower() != ".csv":
        raise ValueError("Choose a new .csv or .mzML file")
    name = "centroid_th" if isinstance(profile, CentroidSpectrum) else "mz_th"
    x = profile.x
    if profile.axis == MASS:
        x = x/THOMSON
    else:
        name = f"{profile.axis.quantity}_{profile.axis.unit}"
    quantity = {"V": "voltage_v", "A": "current_a", "unknown": "intensity"}.get(
        profile.unit, f"{profile.measure}_{profile.unit}")
    if profile.condition == "expected voltage" and profile.axis.quantity == "time":
        quantity = "expected_voltage_v"
    if isinstance(profile, BinnedSpectrum):
        header = (f"left_{name}", f"right_{name}", quantity)
        columns = (x[:-1], x[1:], profile.values)
    else:
        header, columns = (name, quantity), (x, profile.values)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(zip(*columns, strict=True))


def read_file(path, *, scan="", source=None):
    """Read one explicit profile, centroid list or waveform. Never infer structure from peak shape."""
    path = Path(path)
    if source is None:
        stat = path.stat()
        source = f"local-{stat.st_dev}-{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}"
    if path.name.lower().endswith((".mzml", ".mzml.gz")):
        try:
            from ..adapters.mzml.reader import read_spectrum, spectra
        except ImportError as exc:
            raise ValueError("mzML reading requires the optional msdesign[spectra] dependencies") from exc
        if scan and not scan.startswith("#"):
            return read_spectrum(path, scan, source=source)
        number = int(scan[1:]) if scan else 1
        if number < 1:
            raise ValueError("Use a native spectrum ID or scan position starting at #1")
        with closing(spectra(path, source=source)) as scans:
            selected = next(islice(scans, number-1, number), None)
            if selected is None:
                raise ValueError(f"No scan at position #{number} in this mzML file")
            return selected
    with path.open(encoding="utf-8-sig") as stream:
        header = tuple(k.strip() for k in next(csv.reader(stream), ()))
        if header in (("left_flight_time_s", "right_flight_time_s", "total_count"),
                      ("left_mz_th", "right_mz_th", "total_count")):
            table = np.loadtxt(stream, delimiter=",", ndmin=1, comments=None, dtype="f8,f8,i8",
                               converters={2: int})
            a, b, n = table["f0"], table["f1"], table["f2"]
            if not len(n) or not np.array_equal(a[1:], b[:-1]):
                raise ValueError("Preserve all bin boundaries in order")
            mass = header[0] == "left_mz_th"
            return BinnedSpectrum(MASS if mass else Axis("flight_time", "s"),
                                  np.r_[a[0], b]*(THOMSON if mass else 1.), n,
                                  "count", "total", (Origin(source, "bins"),), condition=source)
        columns = np.loadtxt(stream, delimiter=",", ndmin=2, comments=None, quotechar='"')
    if columns.shape[1] != 2 or len(header) != 2:
        raise ValueError("Expected a header and two numeric columns")
    x, values = columns.T
    origin = Origin(source, "table")
    if header[0] in ("mz_th", "m/z (Th)", "centroid_th"):
        centroid = header[0] == "centroid_th"
        cls = CentroidSpectrum if centroid else SampledSpectrum
        if header[1].lower() == "intensity":
            unit, measure = "unknown", "unknown" if centroid else "sample"
        elif header[1] in ("voltage_v", "current_a") and not centroid:
            unit, measure = header[1][-1].upper(), "sample"
        else:
            measure, _, unit = header[1].partition("_")
        return cls(MASS, x*THOMSON, values, unit, measure, (origin,))
    if header[0] in ("time_s", "flight_time_s"):
        axis = Axis(header[0][:-2], "s")
        if header == ("time_s", "expected_voltage_v"):
            return SampledSpectrum(axis, x, values, "V", "sample", (origin,), condition="expected voltage")
        if header[1] in ("voltage_v", "current_a"):
            return SampledSpectrum(axis, x, values, header[1][-1].upper(), "sample", (origin,), condition=source)
        if header[1] in ("sample_code", "mean_code"):
            return SampledSpectrum(axis, x, values, "code", header[1].split("_")[0], (origin,), condition=source)
    if header[0] == "signal_frequency_Hz":
        unit = {"voltage_v": "V", "current_a": "A", "amplitude_code": "code"}.get(header[1])
        if unit:
            return SampledSpectrum(Axis("signal_frequency", "Hz"), x, values, unit, "amplitude", (origin,))
    raise ValueError("Use time_s or flight_time_s with voltage_v or current_a, or mz_th or centroid_th with intensity")


def voltage_data(profile, *, channel):
    if (type(profile) is not SampledSpectrum or profile.axis.quantity != "time" or profile.unit != "V"
            or profile.measure != "sample" or profile.condition == "expected voltage"):
        raise ValueError("Open a complete pre-discriminator voltage CSV with time_s,voltage_v")
    formation.complete(profile)
    source = profile.origins[0].source
    return dict(signal_info=dict(source=source, channel=("external", channel), scope="hardware"),
                signal_s=profile.x, signal_v=profile.values)


def frequency(profile):
    """Coherent amplitude of the recorded time series, without filling missing samples."""
    return processing.frequency_spectrum(profile, window="hann", scaling="amplitude")


def relative(profile):
    """Display one complete record on its own positive base peak, retaining the original measure."""
    formation.complete(profile)
    return processing.normalize(profile, denominator=np.max(profile.values, initial=0.), basis="base peak")


def voltage_summary(data):
    gaps = np.diff(data["signal_s"])*1.e9
    if not len(gaps):
        return "One voltage sample. Timing requires an uninterrupted trace."
    return (f"Observed spacing {gaps.min():.6g}–{gaps.max():.6g} ns. "
            "Choose a timer or ADC. Check the maximum gap and timer period in Readout.")


def integrate_current(profile, *, start_s, stop_s, max_gap_s, baseline_a):
    if (type(profile) is not SampledSpectrum or profile.axis.quantity != "time" or profile.unit != "A"
            or profile.measure != "sample"):
        raise ValueError("Open a time_s,current_a trace for charge integration")
    trace = Waveform(("external", "current"), profile.x, profile.values, "A")
    net, _ = integrate(trace, [start_s], [stop_s], baseline_a=baseline_a, max_gap_s=max_gap_s, initial_c=None)
    if not np.isfinite(net.values[0]):
        raise ValueError("The integration gate contains a gap or extends beyond the recorded current")
    return net


def calibrate(profile, references, *, polarity):
    """Fit reference (seconds, Th) pairs and retain only fully calibrated samples or bins."""
    if profile.axis.quantity != "flight_time":
        raise ValueError("TOF calibration requires a flight-time axis relative to a known trigger")
    if profile.polarity is not None and profile.polarity != polarity:
        raise ValueError("Polarity conflicts with the recorded acquisition")
    refs = [Reference(f"{t} s", f"{m} Th", real64(m)*THOMSON, t, "apex", polarity) for t, m in references]
    condition = profile.condition or profile.origins[0].source
    fit = Calibration.fit_time(refs, weights=np.ones(len(refs)), axis=profile.axis, condition=condition,
                               branch="single", evidence=repr([(r.observation, r.ion) for r in refs]))
    x = profile.x
    valid = (x >= fit.span[0]) & (x <= fit.span[1])
    if isinstance(profile, BinnedSpectrum):
        valid = valid[:-1] & valid[1:]
    rows = np.flatnonzero(valid)
    if not rows.size:
        raise ValueError("No complete samples or bins inside the reference range")
    section = replace(profile.section(int(rows[0]), int(rows[-1])+1), condition=condition, polarity=polarity)
    return fit.apply(section, branch="single"), fit.residuals_ppm(refs, independent=False)


def display_axis(profile):
    if profile.axis == MASS:
        return "m/z (Th)", 1./THOMSON
    if profile.axis.unit == "s":
        return ("Flight time (µs)" if profile.axis.quantity == "flight_time" else "Time (µs)"), 1.e6
    return f"{profile.axis.quantity.replace('_', ' ').capitalize()} ({profile.axis.unit})", 1.


def summary(profile):
    """Expose acquisition identity and scan coordinates without conflating profile points and peaks."""
    parts = [profile.origins[0].record, f"{len(profile.values):,} rows", type(profile).__name__.replace("Spectrum", "")]
    if profile.polarity:
        parts.append("Positive" if profile.polarity == 1 else "Negative")
    for axis, value in profile.coordinates:
        if np.ndim(value):
            continue
        if axis.quantity == "ms_level":
            parts.append(f"MS{value:g}")
        elif axis.quantity == "retention_time":
            parts.append(f"Retention {value:.7g} s")
        elif axis.quantity == "selected_mass_per_charge":
            parts.append(f"Precursor {value/THOMSON:.7g} Th")
    return "   ·   ".join(parts)


def report(profile, *, start=None, stop=None, background=0., max_gap=None):
    """Measure one selected region in display coordinates without mutating the original data."""
    if isinstance(profile, CentroidSpectrum):
        return f"{len(profile.values):,} reported centroids. No profile widths available."
    label, factor = display_axis(profile)
    x = profile.positions*factor
    if start is not None or stop is not None:
        selected = np.flatnonzero((x >= (-np.inf if start is None else start))
                                  & (x <= (np.inf if stop is None else stop)))
        if not selected.size:
            raise ValueError("No samples or bin centers in this window")
        profile = profile.section(int(selected[0]), int(selected[-1])+1)
    if not len(profile.values):
        return "Empty record"
    gap = max_gap/factor if max_gap is not None else np.max(abs(np.diff(profile.positions)), initial=0.)
    if not gap:
        return f"One point at {profile.positions[0]*factor:.8g} with value {profile.values[0]:.8g}"
    result = peaks.measure(profile, background=background, max_gap=gap)
    unit = label.split("(")[-1][:-1]
    parts = []
    if result.apex is not None:
        parts.append(f"Apex {result.apex*factor:.8g} {unit}")
    if result.interpolated_apex is not None:
        parts.append(f"Interpolated apex {result.interpolated_apex*factor:.8g} {unit}")
    if result.height is not None:
        parts.append(f"Height {result.height:.7g} {profile.unit}")
    if result.centroid is not None:
        parts.append(f"Centroid {result.centroid*factor:.8g} {unit}")
    if result.half is not None:
        parts.append(f"FWHM {result.half.width*factor:.6g} {unit}")
        if profile.axis == MASS:
            power = equivalent_resolution(value=result.half.mode, slope=1., width=result.half.width)
            parts.append(f"Resolving power {power:,.5g}")
    return "   ·   ".join((*parts, *result.limits))
