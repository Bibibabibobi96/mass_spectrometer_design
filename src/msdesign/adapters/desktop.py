"""These local tools share the research workstation. An existing job takes priority."""

import stat

EXCLUSIVE_PROCESSES = ("simion", "comsol")


def file_stamp(path):
    """Short-lived evidence for a file referenced directly by a native tool, never a reuse key."""
    info = path.stat(follow_symlinks=False)
    if not info.st_size or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"原生输入为空或已替换 {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
