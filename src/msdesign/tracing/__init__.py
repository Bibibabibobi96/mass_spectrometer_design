"""追踪和观测接口。"""


def trace_reference(source, *, field, plane_z_m, direction, duration_s):
    from .reference import trace_reference as trace

    return trace(source, field=field, plane_z_m=plane_z_m, direction=direction,
                 duration_s=duration_s)

