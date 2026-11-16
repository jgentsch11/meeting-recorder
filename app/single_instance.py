"""Single-instance guard: an exclusive flock held for the process lifetime. Stdlib only."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path


def acquire_instance_lock(path: Path) -> int | None:
    """Take a non-blocking exclusive flock on `path` (created if needed).

    Returns the open fd (keep it open: closing it, or exiting, releases the
    lock) or None if another process holds it. The fd is not inherited by
    child processes (Python fds are non-inheritable by default)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    try:  # informational only: the pid of the holder
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
    except OSError:
        pass
    return fd


def release_instance_lock(fd: int) -> None:
    os.close(fd)
