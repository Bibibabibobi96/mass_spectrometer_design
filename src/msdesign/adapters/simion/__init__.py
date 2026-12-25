"""Expose the selected SIMION capability without loading unrelated readers or writers."""

_REQUESTS = ("native_inputs", "programs",
             "basis_request", "flight_request", "prepare_basis", "fly",
             "flight_interval", "sweep_inputs", "workbench_inputs", "workbench_bindings", "export_workbench")
_TRACKS = ("EXTRACTION_METHOD", "FlightTracks", "read_trajectories", "read_flight", "require_tracks",
           "MOTION_FILES", "contact_inputs", "occupied_nodes", "read_window")
__all__ = _REQUESTS + _TRACKS


def __getattr__(name):
    if name in _REQUESTS:
        from . import requests
        return getattr(requests, name)
    if name in _TRACKS:
        from . import trajectories
        return getattr(trajectories, name)
    raise AttributeError(name)
