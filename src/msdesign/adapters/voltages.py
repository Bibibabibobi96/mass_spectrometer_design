"""Lower a fixed voltage table to scalar formulas, without loading a model or a PA."""

from math import tau
import re

from ..fields.drive import PulseDrive, RFDrive, Ramp, SampledDrive, Segments, StaticDrive, SumDrive, Sweep
from ..fields.wiring import DriveTable
from ..physics.quantities import real64


def _interval(d):
    return d.start_s, d.stop_s, d.stop_s-d.start_s


def expressions(table, *, choose, math_prefix, sampled, window_s, groups, active_groups=None,
                interval=_interval, prefix="ms_"):
    """Emit dimensionless SI numbers. The target supplies clock ms_t, units and branch syntax."""
    if type(table) is not DriveTable:
        raise ValueError("Specify named voltage table")
    parameters, inputs, outputs = {}, {}, {}
    minimum, maximum = math_prefix+"min", math_prefix+"max"

    def parameter(name, value):
        parameters[name] = value
        return name

    if window_s is not None:
        window_s = tuple(map(real64, window_s))
        if len(window_s) != 2 or window_s[0] > window_s[1]:
            raise ValueError("Specify ordered experiment time window")

    def active(window, start, stop):
        if not window:
            return window
        lo, hi = max(start, window[0]), min(stop, window[1])
        return (lo, hi) if lo <= hi and lo < stop else ()

    def formula(d, name, window=window_s):
        if type(d) is StaticDrive:
            return parameter(name+"_v", d.amplitude_v)
        if type(d) is SumDrive:
            return "("+"+".join(formula(term, f"{name}_{i}", window) for i, term in enumerate(d.terms))+")"
        if type(d) is Segments:
            limits = (-float("inf"), *d.switches_s, float("inf"))

            def piece(i, label):
                return formula(d.pieces[i], label, active(window, limits[i], limits[i+1]))

            value = piece(len(d.switches_s), name+"_last")
            for i, edge in reversed(list(enumerate(d.switches_s))):
                value = choose(edge, piece(i, f"{name}_{i}"), value)
            return value
        if type(d) is PulseDrive:
            high = parameter(name+"_step_v", d.amplitude_v)
            low = parameter(name+"_bias_v", d.bias_v)
            if d.stop_s is None:
                return f"({low}+" + choose(d.start_s, "0", high) + ")"
            edges = iter(d.breaks_s)
            windows = [choose(a, "0", choose(b, high, "0"))
                       for a, b in zip(edges, edges)]
            return "("+"+".join([low, *windows])+")"
        if type(d) is Ramp:
            a = parameter(name+"_start_v", d.start_v)
            b = parameter(name+"_stop_v", d.stop_v)
            start, _, duration = interval(d)
            u = f"{minimum}(1,{maximum}(0,(ms_t-({start}))/{duration}))"
            w = u if d.shape == "linear" else f"({u}*{u}*(3-2*{u}))"
            return f"((1-{w})*{a}+{w}*{b})"
        if type(d) is SampledDrive:
            if window != ():
                require_coverage(d, window)
            signal = sampled(d, name+"_samples")
            if d.scale_v is not None:
                signal = f"({parameter(name+'_scale_v', d.scale_v)}*{signal})"
            value = f"({parameter(name+'_ref_v', d.reference_v)}+{signal})"
            if d.outside == "zero":
                end = choose(d.breaks_s[-1], value, "0", inclusive=True, fixed=True)
                return choose(d.breaks_s[0], "0", end, fixed=True)
            return value
        if type(d) is not RFDrive:
            raise ValueError("Unsupported voltage waveform")
        a, f = d.amplitude_v, d.frequency_hz
        if d.stop_s is not None:
            window = active(window, -float("inf"), d.stop_s)
        amp = parameter(name+"_peak_v", a) if type(a) is float else formula(a, name+"_env", window)
        epoch = parameter(name+"_epoch_s", d.time_zero_s)
        phase = parameter(name+"_phase_rad", d.phase_rad)
        if type(f) is Sweep:
            lo = parameter(name+"_start_hz", f.start_hz)
            hi = parameter(name+"_stop_hz", f.stop_hz)
            start, stop, duration = interval(f)

            def integral(t):
                dt = f"({t}-({start}))"
                u = f"{maximum}(0,{minimum}({dt},{duration}))"
                return (f"({lo}*{minimum}({dt},0)+({lo}+0.5*({hi}-{lo})/{duration}*{u})*{u}"
                        f"+{hi}*{maximum}(0,{t}-({stop})))")

            cycles = f"({integral('ms_t')}-{integral(epoch)})"
        else:
            cycles = parameter(name+"_hz", f)+f"*(ms_t-{epoch})"
        trig = math_prefix + ("sin" if d.waveform == "sine" else "cos")
        v = f"(({d.polarity})*{amp}*{trig}({tau}*({cycles})+{phase}))"
        return v if d.stop_s is None else choose(d.stop_s, v, "0")

    keys = groups if active_groups is None else [k for k in groups if k in active_groups]
    needed = table.channels if active_groups is None else set(table.input_order(keys))
    # The ordinal separates paths that collapse to the same legal native spelling.
    names = {key: f"{prefix}u{i}_" + re.sub(r"[^a-zA-Z0-9_]", "_", "_".join(key))
             for i, key in enumerate(table.input_order(groups), 1) if key in needed}
    for key, name in names.items():
        inputs[name] = formula(table.channels[key], name)
    if table.wiring is None:
        outputs.update(names)
    else:
        for key in keys:
            row = table.wiring.rows[key]
            # An immutable wiring offset has no independent adjustment in either UI.
            terms = [str(row.offset_v)] if row.offset_v or not row.gains else []
            terms.extend(f"({gain})*{names[k]}" for k, gain in sorted(row.gains.items()))
            outputs[key] = "("+"+".join(terms)+")"
    return names, parameters, inputs, outputs


def require_coverage(drive, window_s):
    """Check only the active extent of each measured input before staging."""
    if drive.outside == "reject":
        if window_s is None or window_s[0] < drive.breaks_s[0] or window_s[1] > drive.breaks_s[-1]:
            raise ValueError("Sampled waveform does not cover requested window")
