"""离线读观测时不加载参考积分器。"""

__all__ = ["trace_reference", "trace_rf_reference"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import reference

    return getattr(reference, name)
