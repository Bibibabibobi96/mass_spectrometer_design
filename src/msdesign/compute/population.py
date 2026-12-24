"""Organize independent births without changing the denominator, clock or numerical method."""

from ..physics.quantities import integer
from ..tracing.motion import MotionOrigin, checked_tracks


def _size(value):
    n = integer(value)
    if n <= 0:
        raise ValueError("Positive independent batch size required")
    return n


def new_ranges(source, batch_size, *, assigned=()):
    """Yield only gaps in this release. Exclude every claimed interval, even unresolved work."""
    source.require_population()
    count = len(source.particle_id)
    gaps, cursor = [], 0
    for start, stop in sorted((integer(a), integer(b)) for a, b in assigned):
        if not cursor <= start < stop <= count:
            raise ValueError("Overlapping or foreign population ranges")
        gaps.append((cursor, start))
        cursor = stop
    gaps.append((cursor, count))
    for start, stop in gaps:
        while start < stop:
            n = _size(batch_size(stop-start) if callable(batch_size) else batch_size)
            end = min(start+n, stop)
            yield start, (start, end)
            start = end


def independent_births(source, batch_size, *, assigned=()):
    """Split only independent births in a prescribed environment, with one clock and original IDs."""
    for key, (start, stop) in new_ranges(source, batch_size, assigned=assigned):
        yield key, source.batch(source.particle_id[start:stop])


def ordered_native_tracks(source, parts):
    """Join by original row, retaining every producing trial. Never invent a common native run."""
    source.require_population()
    ordered = [None] * len(source.particle_id)
    for start, trial, tracks in parts:
        start = integer(start)
        tracks = tuple(tracks)
        end = start + len(tracks)
        if (not tracks or start < 0 or end > len(ordered)
                or not isinstance(trial, str) or not trial.strip()):
            raise ValueError("Missing trial or foreign birth range")
        batch = source.batch(source.particle_id[start:end])
        checked_tracks(batch, tracks)
        MotionOrigin(batch, trial).require_same(tracks[0].origin)
        if any(t is not None for t in ordered[start:end]):
            raise ValueError("Overlapping birth ranges")
        ordered[start:end] = tracks
    if any(t is None for t in ordered):
        raise ValueError("Incomplete birth ranges")
    return tuple(ordered)


def trace_population(source, problem, *, dispatch=None, batch_size=None, sample_times_s=None):
    """Run a Prescribed flight. Only the solver decides how to join real products."""
    source.require_population()
    if not callable(getattr(problem, "flight", None)):
        raise TypeError("Only independent flights in prescribed environments can be split")
    count = len(source.particle_id)
    if dispatch is None or not count:
        return problem.flight(source, problem.conditions(), sample_times_s)
    if sample_times_s is not None:
        source.rows_for(sample_times_s.keys(), coverage="complete")
    if batch_size is None:
        raise ValueError("Specify a measured batch size or a function of remaining births")

    def batches():
        for key, batch in independent_births(source, batch_size):
            times = None if sample_times_s is None else {int(k): sample_times_s[k] for k in batch.particle_id}
            yield key, (batch, times)

    n = None if callable(batch_size) else _size(batch_size)
    parts = dispatch(problem, batches(), prepare=True, count=None if n is None else (count+n-1)//n)
    return problem.assemble(source, ((done.key, done.result()) for done in parts))
