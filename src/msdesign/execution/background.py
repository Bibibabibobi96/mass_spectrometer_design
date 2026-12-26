"""Start the local calculation owner once, independently of its observing window."""
import os
import subprocess
import sys

from .ownership import _exclusive


def submission():
    """Serialize the short check-and-publish step across desktop windows."""
    return _exclusive("submission.owner")


def launch(folder):
    args = [] if getattr(sys, "frozen", False) else ["-m", "msdesign.application.jobs"]
    env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (folder/"controller.log").open("ab") as log:
        return subprocess.Popen([sys.executable, *args, "--work", str(folder)], env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).pid


def identity():
    import psutil
    p = psutil.Process()
    return p.pid, p.create_time()


def active(pid, created):
    import psutil
    try:
        return psutil.Process(pid).create_time() == created
    except psutil.Error:
        return False
