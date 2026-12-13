"""A lock shared by threads, processes and nodes on /dpc.

``fcntl`` mode takes a POSIX record lock (``fcntl.lockf``) on a dedicated lock file, never on
the data file (closing any descriptor of a file drops a POSIX lock held on it). POSIX locks are
per process, so a threading lock per path is taken first. ``mkdir`` mode creates a lock
directory (atomic on POSIX file systems) and breaks a lock older than ``stale_s`` by renaming it
aside; it is the fallback when fcntl does not hold across nodes.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

_thread_locks: dict[str, threading.RLock] = {}
_thread_locks_guard = threading.Lock()


def _thread_lock(path: str) -> threading.RLock:
    with _thread_locks_guard:
        lk = _thread_locks.get(path)
        if lk is None:
            lk = _thread_locks[path] = threading.RLock()
        return lk


@contextlib.contextmanager
def shared_lock(path: str | Path, mode: str = "fcntl", stale_s: float = 120.0,
                poll_s: float = 0.02) -> Iterator[None]:
    """Exclusive lock on ``path`` (a lock file, or a lock directory in mkdir mode)."""
    p = str(path)
    tl = _thread_lock(p)
    with tl:
        if mode == "fcntl":
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o664)
            try:
                fcntl.lockf(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.lockf(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        elif mode == "mkdir":
            d = p + ".d"
            Path(d).parent.mkdir(parents=True, exist_ok=True)
            while True:
                try:
                    os.mkdir(d)
                    break
                except FileExistsError:
                    try:
                        age = time.time() - os.stat(d).st_mtime
                    except FileNotFoundError:
                        continue
                    if age > stale_s:
                        with contextlib.suppress(OSError):
                            os.rename(d, f"{d}.stale.{uuid.uuid4().hex[:8]}")
                        continue
                    time.sleep(poll_s)
            try:
                yield
            finally:
                # The empty lock directory this process created is its own lock, not data.
                with contextlib.suppress(OSError):
                    os.rmdir(d)
        else:
            raise ValueError(f"unknown lock mode {mode!r}")
