"""Lower a fixed voltage table to scalar formulas, without loading a model or a PA."""

from math import tau

from ..fields.drive import PulseDrive, RFDrive, Ramp, SampledDrive, Segments, StaticDrive, SumDrive, Sweep
from ..fields.wiring import DriveTable


def expressions(table, *, choose, math_prefix, groups=None):
    """Emit dimensionless SI numbers. The target supplies clock ms_t, units and branch syntax."""
    if type(table) is not DriveTable:
        raise ValueError("须指定具名电压表")
    parameters, inputs, outputs = {}, {}, {}
    minimum, maximum = math_prefix+"min", math_prefix+"max"

    def parameter(name, value):
        parameters[name] = value
        return name

    def formula(d, name):
        if type(d) is StaticDrive:
            return parameter(name+"_v", d.amplitude_v)
        if type(d) is SumDrive:
            return "("+"+".join(formula(term, f"{name}_{i}") for i, term in enumerate(d.terms))+")"
        if type(d) is Segments:
            value = formula(d.pieces[-1], name+"_last")
            for i, edge in reversed(list(enumerate(d.switches_s))):
                value = choose(edge, formula(d.pieces[i], f"{name}_{i}"), value)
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
            u = f"{minimum}(1,{maximum}(0,(ms_t-({d.start_s}))/{d.stop_s-d.start_s}))"
            w = u if d.shape == "linear" else f"({u}*{u}*(3-2*{u}))"
            return f"((1-{w})*{a}+{w}*{b})"
        if type(d) is SampledDrive:
            raise ValueError("当前解析转换不支持实测采样表，不得擅自重采样")
        if type(d) is not RFDrive:
            raise ValueError("不支持此电压波形")
        a, f = d.amplitude_v, d.frequency_hz
        amp = parameter(name+"_peak_v", a) if type(a) is float else formula(a, name+"_env")
        epoch = parameter(name+"_epoch_s", d.time_zero_s)
        phase = parameter(name+"_phase_rad", d.phase_rad)
        if type(f) is Sweep:
            lo = parameter(name+"_start_hz", f.start_hz)
            hi = parameter(name+"_stop_hz", f.stop_hz)
            duration = f.stop_s-f.start_s

            def integral(t):
                dt = f"({t}-({f.start_s}))"
                u = f"{maximum}(0,{minimum}({dt},{duration}))"
                return (f"({lo}*{minimum}({dt},0)+({lo}+0.5*({hi}-{lo})/{duration}*{u})*{u}"
                        f"+{hi}*{maximum}(0,{t}-({f.stop_s})))")

            cycles = f"({integral('ms_t')}-{integral(epoch)})"
        else:
            cycles = parameter(name+"_hz", f)+f"*(ms_t-{epoch})"
        trig = math_prefix + ("sin" if d.waveform == "sine" else "cos")
        v = f"(({d.polarity})*{amp}*{trig}({tau}*({cycles})+{phase}))"
        return v if d.stop_s is None else choose(d.stop_s, v, "0")

    keys = table.groups if groups is None else groups
    needed = keys if table.wiring is None else {k for g in keys for k in table.wiring[g].gains}
    names = {key: f"ms_u{i}" for i, key in enumerate(sorted(needed), 1)}
    for key, name in names.items():
        inputs[name] = formula(table.channels[key], name)
    if table.wiring is None:
        outputs.update(names)
    else:
        for i, key in enumerate(sorted(keys), 1):
            row = table.wiring[key]
            terms = [parameter(f"ms_b{i}_v", row.offset_v)]
            terms.extend(f"({gain})*{names[k]}" for k, gain in sorted(row.gains.items()))
            outputs[key] = "("+"+".join(terms)+")"
    return names, parameters, inputs, outputs
