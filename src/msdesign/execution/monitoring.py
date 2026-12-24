"""Optional process-tree sampling. Observation never owns or terminates a process."""
from time import perf_counter
import subprocess


def observed_wait(proc, usage, *, interval_s, timeout):
    """Keep the latest CPU and I/O counters per observed lifetime, never sum individual peaks."""
    import psutil
    started = perf_counter()
    usage.update(source="psutil", scope="process_tree", coverage="sampled",
                 interval_s=interval_s, samples=0, peak_rss_bytes=None, peak_private_bytes=None)
    counters = {}
    root = None
    while True:
        try:
            if root is None:
                root = psutil.Process(proc.pid)
                usage["created_s"] = root.create_time()
            if not root.is_running():
                raise psutil.NoSuchProcess(proc.pid)
            rss = private = threads = 0
            for p in (root, *root.children(recursive=True)):
                with p.oneshot():
                    memory = p.memory_info()
                    cpu = p.cpu_times()
                    io = p.io_counters() if hasattr(p, "io_counters") else None
                    counters[p.pid, p.create_time()] = (cpu.user + cpu.system, io)
                    rss += memory.rss
                    threads += p.num_threads()
                    if private is not None:
                        private = private + memory.private if hasattr(memory, "private") else None
            usage["samples"] += 1
            usage["last_memory"] = rss, private
            usage["peak_threads"] = max(usage.get("peak_threads", 0), threads)
            usage["peak_rss_bytes"] = max(usage["peak_rss_bytes"] or 0, rss)
            if private is not None:
                usage["peak_private_bytes"] = max(usage["peak_private_bytes"] or 0, private)
        except (psutil.Error, OSError, NotImplementedError):
            usage["coverage"] = "partial"
            usage.pop("last_memory", None)
        usage["processes"] = len(counters)
        if counters:
            usage["cpu_s"] = sum(t for t, _ in counters.values())
            if all(io is not None for _, io in counters.values()):
                for name in ("read_bytes", "write_bytes"):
                    usage[name] = sum(getattr(io, name) for _, io in counters.values())
        left = None if timeout is None else max(0., timeout - (perf_counter() - started))
        try:
            return proc.wait(timeout=interval_s if left is None else min(interval_s, left))
        except subprocess.TimeoutExpired:
            if left is not None and left <= interval_s:
                raise
