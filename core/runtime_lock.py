"""Mutual exclusion for live trading and offline repairs on the same runtime volume."""

import fcntl
from pathlib import Path
from typing import BinaryIO


def acquire_runtime_lock(path: Path, *, live: bool = False) -> BinaryIO:
    """Keep the returned handle open for the lifetime of the bot or repair."""
    db = path.expanduser().resolve()
    marker = db.with_name(db.name + ".bot.lock")
    if live:
        marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Only a lock-aware live bot may initialize the marker. Never unlink it.
        handle = marker.open("ab" if live else "rb")
    except FileNotFoundError as exc:
        raise RuntimeError("Missing runtime lock. Start the updated bot once, then stop it before repair.") from exc
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError("Runtime busy: the live bot or another repair holds the lock.") from exc
    except BaseException:
        handle.close()
        raise
    return handle
