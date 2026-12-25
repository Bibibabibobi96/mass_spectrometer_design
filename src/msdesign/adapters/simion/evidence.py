"""SIMION command evidence and native array products."""
from ...invocations.operation import Evidence, Files

_FLY = [b"MSDESIGN_FLY_REQUESTED", b"MSDESIGN_FLY_STARTED",
        b"MSDESIGN_FLY_COMPLETED", b"MSDESIGN_COMMAND_COMPLETED"]


def pa_files(work, stem, names):
    """Even a fractional GEM can yield only grid-aligned nodes and no sidecar."""
    surface = work / (stem + ".pa-surf")
    if surface.exists():
        if not surface.is_file() or not surface.stat().st_size:
            raise ValueError("Invalid native fractional surface file")
        names += (surface.name,)
    return Files(names)


def observe(work, code, *, action):
    log = work/"process.log"
    lines = log.read_bytes().splitlines() if log.is_file() else []
    # A segment can fail while the outer Lua script still prints its completion marker.
    failed = any(line.lstrip().lower().startswith(b"error,") for line in lines)
    start, end = work/"fly_started", work/"fly_completed"
    started = start.is_file() and start.read_bytes() == b"started\n"
    count = max(int(started), lines.count(_FLY[1]))
    if action == "fly" or count or start.exists() or _FLY[0] in lines:
        if not count:
            rejected = (code and not any(marker in lines for marker in _FLY)
                        and not any((work/name).exists() for name in
                                    ("fly_started", "fly_completed", "trajectory.jsonl", "terminal.json", "drive.jsonl"))
                        and (b"MSDESIGN_SEED_REJECTED" in lines
                             or any(line.startswith(b"lua: IOB file loading failed:") for line in lines)))
            return Evidence(False, "fly", 0 if rejected else None)
        done = (started and end.is_file() and end.read_bytes() == b"completed\n"
                and [line for line in lines if line in _FLY] == _FLY)
        return Evidence(done and not failed, "fly", count)
    if failed:
        return Evidence(False)
    if action == "refine":
        start, end = b"MSDESIGN_REFINE_STARTED ", b"MSDESIGN_FIELD_COMPLETED"
        events = [line for line in lines if line.startswith(start) or line == end]
        return Evidence(len(events) == 2 and events[0].startswith(start) and events[1] == end)
    if action == "gem2pa":
        return Evidence(code == 0 and (work/"geometry.pa#").is_file())
    if action == "sample":
        return Evidence(code == 0 and lines.count(b"MSDESIGN_SAMPLE_COMPLETE") == 1)
    raise ValueError("Unknown SIMION action")
