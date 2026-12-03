"""Read-only audit of base-asset fees on closed SELL-origin Bargains."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from typing import Any

from core.runtime_db import runtime_db_path


def audit_buyback_fees(path: Path, *, since: datetime, until: datetime, account: str) -> dict[str, Any]:
    if since.utcoffset() is None or until.utcoffset() is None or since >= until:
        raise ValueError("Supply a valid time window with explicit time zones.")

    # Do not use the runtime DB helpers here: opening through them can migrate the DB.
    uri = path.expanduser().resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT s.swing_id, s.asset_symbol, s.quote_symbol, s.trading_objective, s.close_reason,
                   s.closed_at_ms, e.side, e.quantity, e.fee_amount, e.fee_asset,
                   e.exchange_order_id, e.exchange_trade_id
            FROM spot_swings s
            JOIN spot_swing_executions e ON e.swing_id = s.swing_id
            WHERE s.account_key = ? AND s.origin_side = 'sell' AND s.status = 'closed'
              AND s.closed_at_ms >= ? AND s.closed_at_ms < ?
            ORDER BY s.closed_at_ms, s.swing_id, e.executed_at_ms, e.execution_id
            """,
            (account, int(since.timestamp() * 1000), int(until.timestamp() * 1000)),
        )
        totals: dict[tuple[str, str, str | None], Decimal] = {}
        affected = []
        for swing_id, executions in groupby(rows, key=lambda row: row["swing_id"]):
            fills = list(executions)
            first = fills[0]
            if {fill["side"] for fill in fills} != {"sell", "buy"}:
                continue
            asset, quote, objective = first["asset_symbol"], first["quote_symbol"], first["trading_objective"]
            sold = sum(Decimal(str(fill["quantity"])) for fill in fills if fill["side"] == "sell")
            bought = sum(Decimal(str(fill["quantity"])) for fill in fills if fill["side"] == "buy")
            fee_fills = [
                {
                    "side": fill["side"],
                    "order_id": fill["exchange_order_id"],
                    "trade_id": fill["exchange_trade_id"],
                    "fee_quantity": str(fill["fee_amount"]),
                }
                for fill in fills if fill["fee_asset"] == asset and (fill["fee_amount"] or 0) > 0
            ]
            if not fee_fills:
                continue
            base_fee = sum(Decimal(fill["fee_quantity"]) for fill in fee_fills)
            gross_gap = max(Decimal(0), sold - bought)
            net_gap = max(Decimal(0), sold - bought + base_fee)
            fee_gap = net_gap - gross_gap
            key = (asset, quote, objective)
            totals[key] = totals.get(key, Decimal(0)) + fee_gap
            affected.append({
                "swing_id": swing_id,
                "asset": asset,
                "quote": quote,
                "objective": objective,
                "close_reason": first["close_reason"],
                "closed_at": datetime.fromtimestamp(first["closed_at_ms"] / 1000, tz=UTC).isoformat(),
                "sold": str(sold),
                "gross_bought": str(bought),
                "base_fee": str(base_fee),
                "deficit_before_fee": str(gross_gap),
                "deficit_after_fee": str(net_gap),
                "deficit_from_fee": str(fee_gap),
                "fee_fills": fee_fills,
            })

    return {
        "account": account,
        "since": since.isoformat(),
        "until": until.isoformat(),
        "note": "Historical fee impact only; not the current Target shortfall or a buy plan.",
        "totals": [
            {"asset": asset, "quote": quote, "objective": objective, "deficit_from_fee": str(quantity)}
            for (asset, quote, objective), quantity in totals.items()
        ],
        "bargains": affected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=runtime_db_path())
    parser.add_argument("--account", default="manual_spot")
    parser.add_argument("--since", type=datetime.fromisoformat, required=True, help="Inclusive ISO datetime with offset.")
    parser.add_argument("--until", type=datetime.fromisoformat, help="Exclusive ISO datetime with offset; default is now.")
    args = parser.parse_args()
    try:
        report = audit_buyback_fees(
            args.db_path, since=args.since, until=args.until or datetime.now(UTC), account=args.account,
        )
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"Spot fee audit failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
