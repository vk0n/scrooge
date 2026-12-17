"""Safety boundary for local repairs. Fetch external evidence before entering it."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any
from uuid import uuid4

from core.runtime_db import RUNTIME_DB_SCHEMA_VERSION, append_event_record, read_runtime_db
from core.runtime_lock import acquire_runtime_lock


def _check_schema(db: sqlite3.Connection) -> None:
    version = db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
    if version != RUNTIME_DB_SCHEMA_VERSION:
        raise ValueError(f"Database schema {version}; ops expects {RUNTIME_DB_SCHEMA_VERSION}. "
                         "Use a compatible ops image. No migration attempted.")


def _backup(path: Path, repair_id: str) -> Path:
    directory = path.parent / "ops-backups"
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / f"{path.stem}-{repair_id}.sqlite3"
    # Use a second reader: the first connection holds the write reservation.
    with read_runtime_db(path) as source:
        pages = source.execute("PRAGMA page_count").fetchone()[0]
        size = source.execute("PRAGMA page_size").fetchone()[0]
        if shutil.disk_usage(directory).free < pages * size + 64 * 1024**2:
            raise OSError("Insufficient space for the SQLite backup and 64 MiB of working space.")
        target.touch(mode=0o600, exist_ok=False)
        try:
            with closing(sqlite3.connect(target)) as destination:
                source.backup(destination)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    return target


def guarded_repair(operation: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Run a DB-only action on a borrowed connection, never via runtime bootstrap."""
    @wraps(operation)
    def run(
        *args: Any, path: Path, apply: bool = False, preview_id: str | None = None, **kwargs: Any,
    ) -> dict[str, Any]:
        path = path.expanduser().resolve()
        with read_runtime_db(path) as reader:
            _check_schema(reader)
            preview = operation(*args, path=reader, apply=False, **kwargs)
        if preview.get("idempotent_replay"):
            return {**preview, "apply": apply}
        # No approval state in the live DB. Bind confirmation to the same DB,
        # operation, external evidence and projected changes across CLI invocations.
        stat = path.stat()
        plan = [RUNTIME_DB_SCHEMA_VERSION, str(path), stat.st_dev, stat.st_ino, preview, args, kwargs]
        digest = hashlib.sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]
        if not apply:
            return {**preview, "preview_id": digest}
        if preview_id != digest:
            raise ValueError("Missing or stale preview ID. Review a new preview before --apply PREVIEW_ID.")
        with (
            acquire_runtime_lock(path),
            closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)) as db,
            db,
        ):
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            _check_schema(db)
            if operation(*args, path=db, apply=False, **kwargs) != preview:
                raise ValueError("Repair inputs changed. Preview again.")
            repair_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex
            backup = _backup(path, repair_id)
            result = operation(*args, path=db, apply=True, **kwargs)
            report = {**result, "preview_id": digest, "repair_id": repair_id, "backup": str(backup)}
            append_event_record({
                "event_id": f"ops:{repair_id}",
                "ts": datetime.now(UTC).isoformat(),
                "code": "ops_repair_applied",
                "category": "maintenance",
                "level": "info",
                "context": report,
            }, path=db)
            return report
    return run
