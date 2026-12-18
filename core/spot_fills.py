"""Normalize Binance Spot fills for live settlement and offline reconciliation."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from typing import Any


def finite_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def execution_summary(client: Any, symbol: str, order: dict[str, Any]) -> dict[str, Any]:
    order_id = order.get("orderId")
    snapshot = dict(order)
    deadline = time.monotonic() + 5.0
    while str(snapshot.get("status") or "").upper() not in {"FILLED", "CANCELED", "REJECTED", "EXPIRED"}:
        if time.monotonic() >= deadline or order_id is None:
            break
        time.sleep(0.2)
        try:
            latest = client.get_order(symbol=symbol, orderId=order_id)
        except Exception:  # Binance's FULL response remains authoritative fallback data.
            break
        if isinstance(latest, dict):
            snapshot = latest

    trades: list[dict[str, Any]] = []
    if order_id is not None:
        try:
            raw_trades = client.get_my_trades(symbol=symbol, orderId=order_id)
        except Exception:
            raw_trades = None
        if isinstance(raw_trades, list):
            trades = [item for item in raw_trades if isinstance(item, dict)]
    if not trades and isinstance(order.get("fills"), list):
        trades = [item for item in order["fills"] if isinstance(item, dict)]

    executed_quantity = finite_float(snapshot.get("executedQty")) or 0.0
    executed_quote = finite_float(snapshot.get("cummulativeQuoteQty")) or 0.0
    weighted_quote = 0.0
    weighted_quantity = 0.0
    commissions: dict[str, float] = {}
    fills: list[dict[str, Any]] = []
    latest_time_ms = snapshot.get("updateTime") or order.get("transactTime")
    for fill_index, trade in enumerate(trades):
        quantity = finite_float(trade.get("qty")) or 0.0
        price = finite_float(trade.get("price")) or 0.0
        quote_quantity = finite_float(trade.get("quoteQty"))
        weighted_quantity += quantity
        weighted_quote += quote_quantity if quote_quantity is not None else quantity * price
        commission = finite_float(trade.get("commission")) or 0.0
        commission_asset = str(trade.get("commissionAsset") or "").strip().upper()
        if commission_asset and commission > 0:
            commissions[commission_asset] = commissions.get(commission_asset, 0.0) + commission
        trade_time = trade.get("time")
        if trade_time is not None:
            latest_time_ms = max(int(latest_time_ms or 0), int(trade_time))
        if quantity > 0 and price > 0:
            trade_id = trade.get("id") if trade.get("id") is not None else trade.get("tradeId")
            fills.append(
                {
                    "fill_index": fill_index,
                    "trade_id": str(trade_id) if trade_id is not None else None,
                    "quantity": quantity,
                    "price": price,
                    "quote_quantity": quote_quantity if quote_quantity is not None else quantity * price,
                    "fee_amount": commission if commission > 0 else None,
                    "fee_asset": commission_asset or None,
                    "executed_at_ms": int(trade_time) if trade_time is not None else None,
                }
            )
    recorded_commissions = [(finite_float(trade.get("commission")), trade.get("commissionAsset")) for trade in trades]
    commission_details_complete = (
        bool(fills)
        and executed_quantity > 0
        and math.isclose(weighted_quantity, executed_quantity, rel_tol=1e-9, abs_tol=1e-12)
        and all(amount == 0 or (amount is not None and amount > 0 and asset) for amount, asset in recorded_commissions)
    )
    exchange_executed_at_ms = max(
        (fill["executed_at_ms"] for fill in fills if fill["executed_at_ms"] is not None),
        default=int(latest_time_ms) if latest_time_ms is not None else None,
    )
    if weighted_quantity > 0:
        executed_quantity = weighted_quantity
        executed_quote = weighted_quote
    average_price = executed_quote / executed_quantity if executed_quantity > 0 else None
    if not fills and executed_quantity > 0 and average_price is not None:
        fills.append(
            {
                "fill_index": 0,
                "trade_id": None,
                "quantity": executed_quantity,
                "price": average_price,
                "quote_quantity": executed_quote,
                "fee_amount": None,
                "fee_asset": None,
                "executed_at_ms": int(latest_time_ms) if latest_time_ms is not None else None,
            }
        )
    fee_asset = next(iter(commissions)) if len(commissions) == 1 else None
    fee_amount = commissions.get(fee_asset) if fee_asset is not None else None
    return {
        "status": str(snapshot.get("status") or order.get("status") or "UNKNOWN").upper(),
        "order_id": str(order_id) if order_id is not None else None,
        "client_order_id": str(snapshot.get("clientOrderId") or order.get("clientOrderId") or "") or None,
        "executed_quantity": executed_quantity,
        "submitted_quantity": finite_float(snapshot.get("origQty") or order.get("origQty")) or executed_quantity,
        "executed_quote_quantity": executed_quote,
        "average_price": average_price,
        "fee_amount": fee_amount,
        "fee_asset": fee_asset,
        "commissions": commissions,
        "fills": fills,
        "commission_details_complete": commission_details_complete,
        "exchange_executed_at_ms": exchange_executed_at_ms,
        "executed_at_ms": int(latest_time_ms) if latest_time_ms is not None else int(datetime.now(UTC).timestamp() * 1000),
    }
