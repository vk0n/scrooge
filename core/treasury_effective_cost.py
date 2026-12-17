"""Replay the cost of the Treasury Target without changing ledger PnL."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _TargetEvent:
    at_ms: int
    pair: tuple[str, str]
    quantity_delta: float = 0.0
    basis_delta: float = 0.0
    previous_target: float | None = None
    next_target: float | None = None
    preserve_unit_cost: bool = False


def _pair(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["asset_symbol"]), str(row.get("quote_symbol") or "USDT")


def _quote_cost(transaction: dict[str, Any]) -> float:
    quote = _pair(transaction)[1]
    executed_quote = transaction.get("executed_quote_quantity")
    if executed_quote:
        commissions = transaction.get("commissions")
        if not isinstance(commissions, dict):
            commissions = {}
        fee = commissions.get(quote)
        if fee is None and transaction.get("fee_asset") == quote:
            fee = transaction.get("fee_amount")
        return float(executed_quote) + float(fee or 0.0)
    cost = float(transaction["quantity"]) * float(transaction["price"])
    if transaction.get("fee_asset") == quote:
        cost += float(transaction.get("fee_amount") or 0.0)
    return cost


def replay_treasury_target_costs(
    transactions: list[dict[str, Any]],
    swings: list[dict[str, Any]],
    economics_by_swing: dict[str, dict[str, Any]],
    accumulations: list[dict[str, Any]],
    target_history: dict[str, list[dict[str, Any]]],
) -> dict[tuple[str, str], float]:
    manual_ratchets = {row["transaction_id"]: row for row in target_history["manual"]}
    swing_ratchets = {row["swing_id"]: row for row in target_history["swings"]}
    events = []
    for row in transactions:
        ratchet = manual_ratchets.get(row["transaction_id"], {})
        reconciliation_role = row.get("reconciliation_role")
        if (
            row.get("status", "settled") != "settled"
            or row.get("source") == "binance_strategy"
            or row.get("capital_effect") == "none"
            or row.get("spot_quote_leg")
            or row.get("swing_id")
            or (reconciliation_role and not (reconciliation_role == "duplicate-buy" and ratchet))
        ):
            continue
        kind = row["tx_type"]
        if kind in {"buy", "deposit", "adjustment"} and row.get("price") is not None:
            quantity_delta = float(row["quantity"])
            basis_delta = _quote_cost(row)
        elif kind in {"sell", "withdraw"}:
            quantity_delta = -float(row["quantity"])
            basis_delta = 0.0
        else:
            continue
        events.append(_TargetEvent(
            at_ms=int(ratchet.get("applied_at_ms") or row["executed_at_ms"]),
            pair=_pair(row),
            quantity_delta=quantity_delta,
            basis_delta=basis_delta,
            previous_target=ratchet.get("previous_target_quantity"),
            next_target=ratchet.get("next_target_quantity"),
            preserve_unit_cost=quantity_delta < 0,
        ))

    for swing in swings:
        swing_id = swing["swing_id"]
        economics = economics_by_swing[swing_id]
        if economics["status"] != "closed" or not swing.get("closed_at_ms"):
            continue
        ratchet = swing_ratchets.get(swing_id, {})
        net_asset = float(economics.get("realized_net_asset_change") or 0.0)
        cash_gain = float(economics.get("realized_cash_gain_quote") or 0.0)
        # An inventory shortfall remains outside Target; value it at settlement, not today's price.
        shortfall_cost = max(0.0, -net_asset) * float(economics.get("weighted_closing_price") or 0.0)
        events.append(_TargetEvent(
            at_ms=int(ratchet.get("applied_at_ms") or swing["closed_at_ms"]),
            pair=_pair(swing),
            quantity_delta=max(0.0, net_asset) if swing.get("trading_objective") == "accumulate_asset" else 0.0,
            basis_delta=shortfall_cost - cash_gain,
            previous_target=ratchet.get("previous_target_quantity"),
            next_target=ratchet.get("next_target_quantity"),
        ))

    for row in accumulations:
        events.append(_TargetEvent(
            at_ms=int(row["applied_at_ms"]),
            pair=_pair(row),
            basis_delta=float(row["deployed_quote_quantity"]),
            previous_target=float(row["previous_target_quantity"]),
            next_target=float(row["next_target_quantity"]),
        ))

    for row in target_history["policies"]:
        if row.get("asset_symbol") and row.get("target_quantity") is not None and row.get("updated_at_ms"):
            events.append(_TargetEvent(
                at_ms=int(row["updated_at_ms"]),
                pair=_pair(row),
                next_target=float(row["target_quantity"]),
                preserve_unit_cost=True,
            ))

    positions: dict[tuple[str, str], tuple[float, float]] = {}
    for event in sorted(events, key=lambda event: event.at_ms):
        quantity, basis = positions.get(event.pair, (0.0, 0.0))
        if event.preserve_unit_cost and event.pair not in positions:
            continue
        unit_cost = basis / quantity if quantity > 1e-8 else 0.0
        if event.previous_target is not None:
            quantity = event.previous_target
            basis = unit_cost * quantity
        next_quantity = (
            event.next_target if event.next_target is not None else max(0.0, quantity + event.quantity_delta)
        )
        next_basis = unit_cost * next_quantity if event.preserve_unit_cost else basis + event.basis_delta
        positions[event.pair] = (next_quantity, next_basis if next_quantity > 1e-8 else 0.0)

    return {
        pair: max(0.0, basis / quantity)
        for pair, (quantity, basis) in positions.items()
        if quantity > 1e-8
    }
