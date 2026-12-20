"""Expose the selected SIMION capability without loading unrelated readers or writers."""

_REQUESTS = ("native_inputs", "programs", "preparation_key", "flight_key", "prepare_command",
             "flight_command", "basis_request", "flight_request",
             "flight_interval", "sweep_inputs", "export_workbench")
_TRACKS = ("EXTRACTION_METHOD", "FlightTracks", "read_trajectories", "read_flight", "require_tracks",
           "occupied_nodes")
__all__ = _REQUESTS + _TRACKS


def __getattr__(name):
    if name in _REQUESTS:
        from . import requests
        return getattr(requests, name)
    if name in _TRACKS:
        from . import trajectories
        return getattr(trajectories, name)
    raise AttributeError(name)
