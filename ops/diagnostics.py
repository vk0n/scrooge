"""Local diagnostics only: no exchanges, migrations or portfolio backfills."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.runtime_db import RUNTIME_DB_SCHEMA_VERSION, STATE_SNAPSHOT_KEY, read_runtime_db


def _spot_issues(db: sqlite3.Connection, asset: str | None = None) -> list[dict[str, Any]]:
    rows = db.execute(
        """
        SELECT intent_id, symbol, status,
               json_extract(result_json, '$.reconciliation.duplicate_position_status') AS duplicate_status
        FROM spot_order_intents
        WHERE (? IS NULL OR asset_symbol = ?)
          AND (status IN ('uncertain', 'accounting_error') OR duplicate_status = 'open')
        ORDER BY updated_at_ms DESC
        """,
        (asset, asset),
    )
    return [dict(row) for row in rows]


def check(path: Path | None) -> dict[str, Any]:
    with read_runtime_db(path) as db:
        checks = [row[0] for row in db.execute("PRAGMA quick_check")]
        issues = []
        if checks != ["ok"]:
            return {"issues": ["storage.quick_check"], "quick_check": checks}
        version = db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        report: dict[str, Any] = {
            "schema_version": version,
            "expected_version": RUNTIME_DB_SCHEMA_VERSION,
            "quick_check": "ok",
            "issues": issues,
        }
        if version != RUNTIME_DB_SCHEMA_VERSION:
            issues.append("storage.schema_version")
            return report
        violations = sum(1 for _ in db.execute("PRAGMA foreign_key_check"))
        report["foreign_key_violations"] = violations
        if violations:
            issues.append("storage.foreign_keys")
        report["spot_intents_for_review"] = _spot_issues(db)
        if report["spot_intents_for_review"]:
            issues.append("spot.intents")
        # A past sync warning alone cannot establish that a trade is still missing.
        report["futures_historical_warnings"] = [dict(row) for row in db.execute(
            """
            SELECT code, COUNT(*) AS events, MAX(sort_ts_ms) AS last_at_ms
            FROM event_history
            WHERE code IN ('position_sync_cleared', 'position_sync_unmanaged', 'position_sync_unexpected_fill', 'futures_reconciliation')
            GROUP BY code ORDER BY code
            """
        )]
        return report


def inspect_futures(path: Path | None) -> dict[str, Any]:
    with read_runtime_db(path) as db:
        row = db.execute("SELECT payload_json FROM runtime_state_snapshot WHERE state_key = ?",
                         (STATE_SNAPSHOT_KEY,)).fetchone()
        if row is None:
            return {"issues": ["missing runtime snapshot"]}
        state = json.loads(row[0])
        position = state.get("position") or {}
        issues = [state[key] for key in ("futures_issue", "futures_review") if state.get(key)]
        fields = ("symbol", "side", "size", "entry", "entry_time", "leverage", "position_id",
                  "entry_order_id", "entry_last_fill", "initial_size", "sl", "tp",
                  "emergency_sl", "stop_client_id", "stop_trigger", "stop_status")
        for action in ("open", "close"):
            if position.get(action + "_pending"):
                issues.append(f"Pending {action}")
                fields += (action + "_client_id", action + "_requested_at", f"pending_{action}_order_id")
        return {
            "issues": issues,
            "trading_enabled": state.get("trading_enabled"),
            "local": {key: position[key] for key in fields if key in position} or None,
            "last_observation": state.get("exchange_position"),
            "recent_exits": [dict(r) for r in db.execute(
                "SELECT side, size, entry_time, exit_time, exit_reason, net_pnl FROM trade_history "
                "ORDER BY sort_ts_ms DESC LIMIT 5"
            )],
        }


def inspect_treasury(path: Path | None, asset: str) -> dict[str, Any]:
    with read_runtime_db(path) as db:
        policies = db.execute(
            """SELECT account_key, quote_symbol, target_quantity, minimum_holding_pct, trading_objective
               FROM portfolio_asset_policies WHERE asset_symbol = ?""",
            (asset,),
        ).fetchall()
        swings = db.execute(
            """SELECT swing_id, account_key, quote_symbol, status, opened_at_ms
               FROM spot_swings WHERE asset_symbol = ? AND status != 'closed'
               ORDER BY opened_at_ms DESC""",
            (asset,),
        ).fetchall()
        transactions = db.execute(
            """SELECT transaction_id, account_key, executed_at_ms, tx_type, quantity, quote_symbol, status
               FROM portfolio_transactions WHERE asset_symbol = ?
               ORDER BY executed_at_ms DESC, id DESC LIMIT 10""",
            (asset,),
        ).fetchall()
        intents = _spot_issues(db, asset)
        if not (policies or swings or transactions or intents):
            raise LookupError(f"No Treasury records for {asset}.")
        return {
            "asset": asset,
            "policies": [dict(row) for row in policies],
            "open_bargains": [dict(row) for row in swings],
            "recent_transactions": [dict(row) for row in transactions],
            "spot_intents_for_review": intents,
        }
