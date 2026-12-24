"""Read observations offline without loading reference integrators."""

__all__ = ["trace_axial", "trace_axial_reference", "trace_field", "trace_cascade", "Prescribed"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "Prescribed":
        from .solvers.prescribed import Prescribed
        return Prescribed
    if name == "trace_axial":
        from .solvers.axial_exact import trace_axial
        return trace_axial
    if name == "trace_axial_reference":
        from .solvers.reference import trace_axial_reference
        return trace_axial_reference
    if name == "trace_cascade":
        from .solvers.cascade import trace_cascade
        return trace_cascade
    from .solvers.field import trace_field
    return trace_field
