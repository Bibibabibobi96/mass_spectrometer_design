"""追踪和观测接口。"""


def trace_reference(source, *, field, plane_z_m, direction, duration_s):
    from .reference import trace_reference as trace

    return trace(source, field=field, plane_z_m=plane_z_m, direction=direction,
                 duration_s=duration_s)



def trace_rf_reference(source, *, field, plane, duration_s, steps_per_period=32):
    from .reference import trace_rf_reference as trace

    return trace(source, field=field, plane=plane, duration_s=duration_s,
                 steps_per_period=steps_per_period)
