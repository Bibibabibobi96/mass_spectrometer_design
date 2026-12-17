"""离线读观测时不加载参考积分器。"""

__all__ = ["trace_axial", "trace_axial_reference", "trace_field"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "trace_axial":
        from .solvers.axial_exact import trace_axial
        return trace_axial
    if name == "trace_axial_reference":
        from .solvers.reference import trace_axial_reference
        return trace_axial_reference
    from .solvers.field import trace_field
    return trace_field
