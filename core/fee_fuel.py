"""The Spot BNB operating reserve, independent of managed asset inventory."""

from __future__ import annotations

import sqlite3
import time
from decimal import Decimal, ROUND_DOWN, localcontext
from pathlib import Path
from typing import Any

from core.runtime_db import RuntimeDbError, append_portfolio_transaction, runtime_db_transaction
from core.spot_execution_rules import as_decimal

FUEL_COMMAND = "spot_fee_fuel"
FUEL_PURPOSE = "bnb_fee_fuel"
FUEL_EXPENSE_SOURCE = "binance_fee_fuel"
FUEL_ACCOUNT = "manual_spot"
ZERO = Decimal(0)
CENT = Decimal("0.01")


def is_fee_fuel_order(intent: dict[str, Any]) -> bool:
    return (intent.get("request") or {}).get("order_purpose") == FUEL_PURPOSE


def parse_budget(value: Any) -> Decimal:
    amount = as_decimal(value)
    if amount is None or amount <= 0 or amount.adjusted() > 12 or amount != amount.quantize(CENT):
        raise ValueError("Enter a positive USDT budget with up to two decimal places.")
    return amount


def spendable_for_fuel(portfolio: dict[str, Any], exchange_free: Any) -> Decimal:
    summary = portfolio["summary"]
    managed_binance = sum(
        (as_decimal(row.get("binance_quantity")) or ZERO)
        for row in portfolio["holdings"] if row.get("asset_symbol") == "USDT"
    )
    reserved = (as_decimal(summary.get("vault_reserve_committed")) or ZERO) + (
        as_decimal(summary.get("vault_reserve_retained")) or ZERO
    )
    return max(ZERO, min(
        as_decimal(summary.get("vault_reserve_spendable")) or ZERO,
        min(managed_binance, as_decimal(exchange_free) or ZERO) - reserved,
    )).quantize(CENT, rounding=ROUND_DOWN)


def start_tracking(path: Path, *, started_at_ms: int | None = None) -> None:
    with runtime_db_transaction(path, write=True) as db:
        db.execute(
            "INSERT OR IGNORE INTO spot_fee_fuel_tracking VALUES (?, ?)",
            (FUEL_ACCOUNT, started_at_ms if started_at_ms is not None else time.time_ns() // 1_000_000),
        )


def _tracking_start(db: sqlite3.Connection, account: str) -> int | None:
    row = db.execute(
        "SELECT started_at_ms FROM spot_fee_fuel_tracking WHERE account_key = ?", (account,),
    ).fetchone()
    return int(row["started_at_ms"]) if row is not None else None


def _record_event(
    db: sqlite3.Connection, intent: dict[str, Any], event_id: str, occurred_at_ms: int,
    kind: str, quantity: Decimal, cost: Decimal | None = None,
) -> bool:
    account = intent["account_key"]
    values = (
        account, event_id, occurred_at_ms, kind, intent["source"], intent["symbol"],
        str(quantity.normalize()), str(cost.normalize()) if cost is not None else None,
        intent["intent_id"],
    )
    cursor = db.execute(
        """
        INSERT INTO spot_fee_fuel_events (
            account_key, event_id, occurred_at_ms, kind, source, market, quantity_bnb, cost_quote, intent_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(account_key, event_id) DO NOTHING
        """,
        values,
    )
    if cursor.rowcount:
        return True
    prior = db.execute(
        "SELECT * FROM spot_fee_fuel_events WHERE account_key = ? AND event_id = ?", (account, event_id),
    ).fetchone()
    if tuple(prior) != values:
        raise RuntimeDbError(f"Conflicting Spot fee fuel event {event_id}.")
    return False


def record_order_fees(
    db: sqlite3.Connection, intent: dict[str, Any], fill_summary: dict[str, Any],
) -> None:
    # A fee in the traded base/quote is already represented by the normal settlement.
    if "BNB" in {intent["asset_symbol"], intent["quote_symbol"]}:
        return
    fills = [fill for fill in fill_summary.get("fills") or [] if fill.get("fee_asset") == "BNB"]
    if not fills:
        return
    account = intent["account_key"]
    started_at = _tracking_start(db, account)
    if started_at is None:
        return
    for fill in fills:
        traded_at = fill.get("executed_at_ms") or fill_summary.get("exchange_executed_at_ms")
        quantity = as_decimal(fill.get("fee_amount"))
        trade_id = fill.get("trade_id")
        if traded_at is None or int(traded_at) < started_at or quantity is None or quantity <= 0:
            continue
        if trade_id is None or not str(trade_id).isdigit():
            raise RuntimeDbError("BNB fee has no confirmed Binance trade ID.")
        _record_event(db, intent, f"fee:{intent['symbol']}:{trade_id}", int(traded_at), "fee", quantity)


def record_top_up(
    intent: dict[str, Any], fill_summary: dict[str, Any], cash_transaction: dict[str, Any],
    *, path: Path | None,
) -> None:
    traded_at = fill_summary.get("exchange_executed_at_ms")
    exchange_order = fill_summary.get("order_id")
    quantity = as_decimal(cash_transaction["fee_fuel_bnb_received"])
    cost = as_decimal(cash_transaction["quantity"])
    if not traded_at or not exchange_order or not quantity or quantity <= 0 or not cost or cost <= 0:
        raise RuntimeDbError("BNB top-up is missing a verified order time, quantity or cost.")
    with runtime_db_transaction(path, write=True) as db:
        started_at = _tracking_start(db, intent["account_key"])
        if started_at is None or int(traded_at) < started_at:
            raise RuntimeDbError("BNB top-up precedes the start of fee fuel accounting.")
        inserted = _record_event(db, intent, f"top_up:{exchange_order}", int(traded_at), "top_up", quantity, cost)
        if inserted:
            append_portfolio_transaction(cash_transaction, path=db)


def project_fuel(db: sqlite3.Connection, *, account_key: str = FUEL_ACCOUNT) -> dict[str, Any]:
    started_at = _tracking_start(db, account_key)
    quantity = cost = manual_fees = strategy_fees = untracked_bnb = ZERO
    events = () if started_at is None else db.execute(
        """
        SELECT kind, source, quantity_bnb, cost_quote
        FROM spot_fee_fuel_events
        WHERE account_key = ? AND occurred_at_ms >= ?
        ORDER BY occurred_at_ms, kind, event_id
        """,
        (account_key, started_at),
    )
    with localcontext() as context:
        context.prec = 40
        for event in events:
            amount = Decimal(event["quantity_bnb"])
            if event["kind"] == "top_up":
                quantity += amount
                cost += Decimal(event["cost_quote"])
                continue
            consumed = min(amount, quantity)
            expense = cost if consumed == quantity else cost * consumed / quantity
            quantity -= consumed
            cost -= expense
            untracked_bnb += amount - consumed
            if event["source"] == "strategy":
                strategy_fees += expense
            else:
                manual_fees += expense
    return {
        "started_at_ms": started_at,
        "quantity_bnb": float(quantity),
        "book_value_quote": float(cost),
        "manual_fees_quote": float(manual_fees),
        "strategy_fees_quote": float(strategy_fees),
        "untracked_fees_bnb": float(untracked_bnb),
    }
