"""An on-demand workstation owner. The batch index remains the only trial ledger."""
from contextlib import closing, contextmanager
from pathlib import Path
import os
import subprocess
from threading import Lock, Thread
from time import perf_counter, sleep

from ..store.index import outstanding


_dispatch = Lock()


def claim_dispatch():
    """Local and native batches in this controller draw from the same headroom."""
    if not _dispatch.acquire(blocking=False):
        raise RuntimeError("Process already dispatching work, use one execution layer")
    return _dispatch


def protect_inputs(stack, paths):
    """Deny replacement and writes until the caller releases its read scope."""
    import win32file
    for path in paths:
        handle = win32file.CreateFile(str(path), win32file.GENERIC_READ, win32file.FILE_SHARE_READ,
                                      None, win32file.OPEN_EXISTING, 0, None)
        stack.callback(handle.Close)


def _directory():
    return Path(os.environ["ProgramData"] if os.name == "nt" else "/var/tmp") / "MSDesign"


@contextmanager
def _exclusive(name):
    """Lock byte zero. Preserve the remaining bytes for interruption recovery."""
    folder = _directory()
    folder.mkdir(exist_ok=True)
    with (folder/name).open("a+b") as owner:
        owner.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Workstation already owned: {name}") from exc
        owner.seek(1)
        yield owner


@contextmanager
def workstation(root, *, recovering=False):
    """The OS releases the byte lock on exit. A crash leaves the last index to review."""
    with _exclusive("native.owner") as owner:
        previous = owner.read().decode()
        if previous and (not recovering or Path(previous) != root) and outstanding(Path(previous)):
            raise RuntimeError(f"Review pending trials in {previous}")
        # Byte zero is the lock. Never replace an open lock file.
        owner.truncate(1)
        owner.write(str(root).encode())
        owner.flush()
        os.fsync(owner.fileno())
        try:
            yield
        finally:
            if not outstanding(root):
                owner.truncate(1)


def _name(ident):
    return "Global\\MSDesign-" + ident


def check_idle(prefixes, *, pid=None, siblings=(), ident=None, created=None, work=None):
    """Exclude only children of live sibling jobs, never by name or bare PID."""
    if not prefixes and not pid and work is None:
        return
    import psutil
    if pid:
        try:
            process = psutil.Process(pid)
            if created is None or process.create_time() == created:
                raise RuntimeError(f"Original process still running {pid}")
        except psutil.NoSuchProcess:
            pass
    if os.name == "nt" and prefixes and (ident or siblings):
        import win32api, win32job, win32con
        if ident:
            try:
                job = win32job.OpenJobObject(win32job.JOB_OBJECT_QUERY, False, _name(ident))
            except win32api.error as exc:
                if exc.winerror != 2:
                    raise
            else:
                if _alive(job):
                    raise RuntimeError("Original process group still running")
                work = None
    names = tuple(n.casefold() for n in prefixes)
    for process in psutil.process_iter(["name", "ppid"] if work else ["name"]):
        # After a controller crash Windows can lose the job name before its writers exit.
        if work is not None:
            try:
                if pid and process.info["ppid"] == pid and (created is None or process.create_time() >= created):
                    raise RuntimeError("Original process group still running")
                if work == Path(process.cwd()):
                    raise RuntimeError("Original workspace still in use")
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
        if not (process.info["name"] or "").casefold().startswith(names):
            continue
        if os.name == "nt" and siblings:
            try:
                with closing(win32api.OpenProcess(win32con.PROCESS_QUERY_INFORMATION, False, process.pid)) as handle:
                    if any(win32job.IsProcessInJob(handle, job) for job in siblings):
                        continue
            except win32api.error:
                if not process.is_running():
                    continue
                raise
        raise RuntimeError(f"Native software busy, earlier research takes precedence {process.pid}")


def _alive(job):
    import win32job
    return win32job.QueryInformationJobObject(job, win32job.JobObjectBasicAccountingInformation)["ActiveProcesses"]


def release_readers(readers, proc, group):
    """A wait timeout or lost launcher does not imply the last reader exited."""
    if proc is None or proc.poll() is not None and (group is None or not _alive(group)):
        readers.close()
        return

    def after_exit():
        proc.wait()
        while group is not None and _alive(group):
            sleep(.05)
        readers.close()

    Thread(target=after_exit, daemon=True).start()


def launch(argv, work, stream, ident, managed):
    """Attach before the first instruction. Closing a handle never terminates live research."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    group = None
    if managed and os.name == "nt":
        import psutil, win32job, win32con
        group = win32job.CreateJobObject(None, _name(ident))
        flags |= win32con.CREATE_SUSPENDED
    proc = subprocess.Popen(argv, cwd=work, stdout=stream, stderr=subprocess.STDOUT,
                            creationflags=flags, start_new_session=managed and os.name != "nt")
    created = None
    if group is not None:
        try:
            win32job.AssignProcessToJobObject(group, proc._handle)
            suspended = psutil.Process(proc.pid)
            created = suspended.create_time()
            suspended.resume()
        except Exception:
            # This new process was suspended before it could execute any native command.
            proc.kill()
            proc.wait()
            raise
    return proc, group, created


def drain(group, deadline, usage):
    if group is not None:
        import win32job
        while _alive(group):
            if deadline is not None and perf_counter() >= deadline:
                raise subprocess.TimeoutExpired("native process group", 0)
            sleep(.05)
        counts = win32job.QueryInformationJobObject(group, win32job.JobObjectBasicAccountingInformation)
        peaks = win32job.QueryInformationJobObject(group, win32job.JobObjectExtendedLimitInformation)
        usage.update(group_processes=counts["TotalProcesses"], peak_job_bytes=peaks["PeakJobMemoryUsed"],
                     group_cpu_s=(counts["TotalUserTime"] + counts["TotalKernelTime"])*1e-7)
