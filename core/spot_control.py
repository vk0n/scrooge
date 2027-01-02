"""Owner policy for new automatic Spot commitments, independent of Futures."""
import json
import time

from core.runtime_db import runtime_db_transaction
from core.spot_ledger import append_treasury_event

KEY = "spot_entries"


def _read(db):
    row = db.execute("SELECT payload_json FROM runtime_state_snapshot WHERE state_key=?", (KEY,)).fetchone()
    if row is None:
        # Before the first owner instruction, preserve existing deployment behaviour.
        return {"paused": False, "revision": 0}
    state = json.loads(row[0])
    if (not isinstance(state, dict) or type(state.get("paused")) is not bool
            or type(state.get("revision")) is not int or state["revision"] < 1):
        raise ValueError("Invalid Treasury control state.")
    return state


def spot_entries(path=None):
    with runtime_db_transaction(path) as db:
        return _read(db)


def change_spot_entries(paused: bool, revision: int, *, path=None):
    with runtime_db_transaction(path, write=True) as db:
        current = _read(db)
        if (type(paused) is not bool or type(revision) is not int or revision != current["revision"]
                or current["paused"] == paused):
            raise ValueError("Treasury instructions changed. Review the current state.")
        state = {"paused": paused, "revision": revision + 1}
        db.execute(
            """INSERT INTO runtime_state_snapshot (state_key,payload_json,updated_at_ms) VALUES (?,?,?)
               ON CONFLICT(state_key) DO UPDATE SET payload_json=excluded.payload_json,
               updated_at_ms=excluded.updated_at_ms""",
            (KEY, json.dumps(state), time.time_ns() // 1_000_000),
        )
        message = (
            "I've closed the Treasury to new Bargains and automatic accumulation, Sir. "
            "I'll keep watching my outstanding Bargains for buybacks."
            if paused else
            "I've reopened the Treasury, Sir. I'll look for new Bargains and accumulate assets again."
        )
        if not append_treasury_event(code="treasury_closed" if paused else "treasury_opened",
                                     message=message, context=state, path=db):
            raise RuntimeError("Could not record the Treasury instruction.")
        return {**state, "message": message}
