from __future__ import annotations

import base64
import binascii
import json
import sys
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


_PROJECT_ROOT = _project_root()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.append(str(_PROJECT_ROOT))

from core.runtime_db import count_ledger_entries, list_ledger_entries, runtime_db_path  # noqa: E402
from core.spot_ledger import project_portfolio_transactions  # noqa: E402

_RECOVERY_INTERVAL_SECONDS = 60
_recovery_lock = Lock()
_last_recovery: dict[Path, float] = {}


def recover_live_ledger() -> None:
    path = runtime_db_path()
    with _recovery_lock:
        last = _last_recovery.get(path)
        if last is None or monotonic() - last >= _RECOVERY_INTERVAL_SECONDS:
            project_portfolio_transactions(path=path)
            _last_recovery[path] = monotonic()


def _encode_cursor(cursor: tuple[int, int] | None) -> str | None:
    if cursor is None:
        return None
    raw = json.dumps({"ts": cursor[0], "id": cursor[1]}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str | None) -> tuple[int, int] | None:
    if not cursor:
        return None
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return int(payload["ts"]), int(payload["id"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, binascii.Error, UnicodeDecodeError) as exc:
        raise ValueError("Invalid Ledger cursor.") from exc


def load_ledger(
    *, scope: str = "all", limit: int = 30, cursor: str | None = None, recover: bool = True,
    search: str = "", tone: str = "",
) -> dict[str, Any]:
    before = _decode_cursor(cursor)
    if recover:
        project_portfolio_transactions()
    entries, next_key = list_ledger_entries(
        scope=scope,
        limit=limit,
        before=before,
        search=search, tone=tone,
    )
    return {
        "path": str(runtime_db_path()),
        "scope": scope,
        "entries": entries,
        "returned_entries": len(entries),
        "total_entries": count_ledger_entries(scope=scope, search=search, tone=tone),
        "has_earlier": next_key is not None,
        "next_cursor": _encode_cursor(next_key),
        "warnings": [],
    }
