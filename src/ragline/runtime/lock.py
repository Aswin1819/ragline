"""A lock file that lets only one ingest at a time write to an index.

Two ingests on one index (a nightly job and someone pressing "ingest" in the UI,
or two terminals) both embed every changed document, and whichever finishes last
is activated, even when it listed the files before the other one did. The index
can then go back to older content without anyone noticing.

The lock is a file in the index's ``state_dir``, created atomically with its
content already in it (a hard link from a private file). It holds the owner's
host, process id and start time. A
lock left behind by a process that no longer exists on this host is taken over;
a lock from another host is never taken over, because we cannot see that
process. It covers processes that share one ``state_dir``; ingests running on
different machines against one database need a single scheduler.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..errors import ConflictError


def pid_alive(pid: int) -> bool:
    """Whether a process with this id exists on this machine (never signals it).
    When unsure (no permission to look), the answer is True: a live lock must
    never be taken over."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: it exists, we may not look
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # signal 0 checks existence without delivering anything (POSIX)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


EMPTY_LOCK_GRACE_S = 10.0  # a lock with no owner yet may be one being written right now


def _create(path: Path, me: dict) -> bool:
    """Create the lock file already holding ``me``, or return False if it exists.
    The owner is written to a private file first and hard-linked into place, so
    no other process can ever read a half-written lock."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    tmp.write_text(json.dumps(me), encoding="utf-8")
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    except OSError:  # file system without hard links: atomic create, then write
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(me, fh)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def _remove_if_still(path: Path, owner: dict) -> None:
    """Remove a stale lock, but only the one we judged stale: rename it aside first
    (atomic), and put it back if someone else's fresh lock got there in between."""
    aside = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.stale")
    try:
        os.rename(path, aside)
    except OSError:
        return  # already gone, or replaced and busy: the next attempt re-reads it
    if _read(aside) == owner:
        aside.unlink(missing_ok=True)
        return
    try:  # not the lock we inspected: restore it unless a new one exists already
        os.link(aside, path)
    except OSError:
        pass
    aside.unlink(missing_ok=True)


@contextmanager
def ingest_lock(state_dir: str | Path, what: str = "ingest") -> Iterator[Path]:
    """Hold ``<state_dir>/ingest.lock`` for the duration of the block, or raise ConflictError."""
    path = Path(state_dir) / "ingest.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    me = {"host": socket.gethostname(), "pid": os.getpid(), "started_at": time.time(), "what": what}
    for _ in range(3):  # retries only after removing a stale lock
        if _create(path, me):
            break
        owner = _read(path)
        if not owner:  # unreadable: being written (fallback path) or left corrupt by a crash
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < EMPTY_LOCK_GRACE_S:
                raise ConflictError(f"another ingest is starting on this index ({path}); try again shortly")
            _remove_if_still(path, owner)
            continue
        if owner.get("host") == me["host"] and not pid_alive(int(owner.get("pid") or 0)):
            _remove_if_still(path, owner)
            continue
        since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(owner.get("started_at", 0)))
        raise ConflictError(
            f"another ingest is already running on this index (process {owner.get('pid')} on "
            f"{owner.get('host')}, started {since}). Wait for it to finish; if that process is gone, "
            f"delete {path}."
        )
    else:  # pragma: no cover - only if other processes keep winning the race
        raise ConflictError(f"could not take the ingest lock {path}; try again")
    try:
        yield path
    finally:
        if _read(path) == me:
            path.unlink(missing_ok=True)
