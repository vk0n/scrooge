"""One-off Spot inventory repair. Dry-run unless --apply is passed."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

from api.services.portfolio_service import load_portfolio_snapshot
from bot.spot_execution import SpotOrderExecutor
from core.binance_retry import create_binance_client
from core.runtime_db import (
    append_portfolio_transaction,
    create_spot_order_intent,
    list_portfolio_transactions,
    list_spot_order_intents,
    runtime_db_path,
    update_spot_order_intent,
)
from core.spot_execution_rules import as_decimal, normalize_limit_quantity, validate_market_notional
from core.treasury_ledger import project_portfolio_transaction

ZERO = Decimal(0)
ONE = Decimal(1)
EPSILON = Decimal("0.0000000001")
ACCOUNT = "manual_spot"
PENDING_INTENT_STATUSES = {
    "queueing", "queued", "processing", "validated", "submitted", "accepted",
    "uncertain", "fill_confirmed", "accounting_error", "accounting_updated",
}


def decimal(value: Any) -> Decimal:
    parsed = as_decimal(value)
    if parsed is None:
        raise ValueError(f"Missing or invalid numeric value: {value!r}")
    return parsed


def align(value: Decimal, step: Decimal, *, up: bool) -> Decimal:
    count = value / step
    nearest = count.to_integral_value()
    if abs(count - nearest) <= Decimal("1e-9"):
        count = nearest
    return count.to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR) * step


def fees(client: Any, symbol: str, minimum_rate: Decimal) -> tuple[Decimal, Decimal]:
    rates = client.v3_get_account_commission(symbol=symbol)
    commissions = [rates[name] for name in ("standardCommission", "taxCommission", "specialCommission")]
    result = tuple(
        max(minimum_rate, sum(decimal(rate["taker"]) + decimal(rate[side]) for rate in commissions))
        for side in ("seller", "buyer")
    )
    if not all(ZERO <= rate < Decimal("0.1") for rate in result):
        raise ValueError("Unexpected Binance commission rates; inventory repair stopped.")
    return result[0], result[1]


def validate_repair_identity(asset: str, repair_id: str) -> None:
    if not re.fullmatch(r"[A-Z0-9]{1,20}", asset) or asset in {"USDT", "BNB"}:
        raise ValueError("Supply an existing non-BNB USDT asset.")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", repair_id):
        raise ValueError("Supply a stable repair ID.")


def reclassify_surplus(
    client: Any, path: Path, *, asset: str, repair_id: str, max_surplus: Decimal, apply: bool = False,
) -> dict[str, Any]:
    """Release an existing managed surplus without moving assets on Binance."""
    validate_repair_identity(asset, repair_id)
    if not max_surplus.is_finite() or max_surplus <= ZERO:
        raise ValueError("The maximum surplus must be positive.")
    identity = f"spot-inventory-reclassification:{asset}:{repair_id}"
    report = {"repair_id": repair_id, "asset": asset}
    existing = next((
        entry for entry in list_portfolio_transactions(account_key=ACCOUNT, asset_symbol=asset, path=path)
        if entry["transaction_id"] == identity
    ), None)
    if existing:
        if not existing.get("inventory_repair_reclassification") or existing["status"] != "settled":
            raise ValueError("The reclassification reference was already used; inspect the Ledger.")
        if apply:
            project_portfolio_transaction(existing, path=path)
        return {**report, "status": "already_reclassified", "transaction_id": identity,
                "unmanaged_quantity": decimal(existing["quantity"]),
                "stack_after_reclassification": existing.get("inventory_repair_target")}
    if any(
        intent["asset_symbol"] == asset and intent["account_key"] == ACCOUNT
        for intent in list_spot_order_intents(statuses=PENDING_INTENT_STATUSES, path=path)
    ):
        raise ValueError("Resolve pending Spot intents for this asset before reclassifying inventory.")

    portfolio, _ = load_portfolio_snapshot(reconcile_quote_legs=False)
    holding = next(
        (row for row in portfolio["holdings"] if row["asset_symbol"] == asset and row["quote_symbol"] == "USDT"),
        None,
    )
    if not holding or holding["trading_objective"] != "accumulate_cash" or holding["open_bargain_count"]:
        raise ValueError("Reclassification requires an Accumulate Cash holding with no open Bargains.")
    target = decimal(holding["target_quantity"])
    stack = decimal(holding["quantity"])
    custody = decimal(holding["binance_quantity"])
    if target <= ZERO:
        raise ValueError("Reclassification requires a positive Target.")
    surplus = stack - target
    report.update(target=target, stack=stack)
    if surplus <= EPSILON:
        return {**report, "status": "no_surplus", "unmanaged_quantity": ZERO}
    if surplus > max_surplus + EPSILON:
        raise ValueError(f"Exact surplus {surplus} exceeds the approved maximum {max_surplus}.")
    if surplus > custody:
        raise ValueError("The surplus cannot be allocated entirely from recorded Binance custody.")
    account = client.get_account(recvWindow=5000)
    balance = next((row for row in account["balances"] if row["asset"] == asset), None)
    if not balance or decimal(balance["locked"]) > ZERO or decimal(balance["free"]) + EPSILON < custody:
        raise ValueError("Fresh Binance Free balance does not cover recorded custody, or this asset is locked.")

    report.update(projected_stack=target, unmanaged_quantity=surplus, binance_free=decimal(balance["free"]))
    if not apply:
        return {**report, "status": "reclassification_preview"}
    entry = append_portfolio_transaction({
        "transaction_id": identity,
        "account_key": ACCOUNT,
        "executed_at": datetime.now(UTC).isoformat(),
        "tx_type": "withdraw",
        "asset_symbol": asset,
        "quote_symbol": "USDT",
        "quantity": float(surplus),
        "source": "inventory_reconciliation",
        "status": "settled",
        "custody_location": "binance",
        "capital_effect": "none",
        "inventory_repair_reclassification": True,
        "inventory_repair_id": repair_id,
        "inventory_repair_previous_stack": str(stack),
        "inventory_repair_target": str(target),
        "note": "Reclassified surplus as unmanaged on Binance; no exchange or cash movement.",
    }, path=path)
    project_portfolio_transaction(entry, path=path)
    return {**report, "status": "reclassified", "transaction_id": identity, "stack_after_reclassification": target}


@dataclass(frozen=True)
class Order:
    quantity: Decimal
    price: Decimal
    fee_rate: Decimal

    @property
    def notional(self) -> Decimal:
        return self.quantity * self.price


class InventoryRepair:
    def __init__(
        self, client: Any, path: Path, *, asset: str, repair_id: str,
        max_shortfall: Decimal, max_extra: Decimal,
    ) -> None:
        validate_repair_identity(asset, repair_id)
        if max_shortfall <= ZERO or max_extra <= ZERO:
            raise ValueError("Supply a positive maximum shortfall and a positive USDT budget.")
        self.client, self.path, self.asset, self.repair_id = client, path, asset, repair_id
        self.symbol = asset + "USDT"
        self.max_shortfall, self.max_extra = max_shortfall, max_extra
        self.executor = SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=path)

    def _intents(self) -> list[dict[str, Any]]:
        intents = list_spot_order_intents(path=self.path)
        if any(
            intent["status"] in PENDING_INTENT_STATUSES
            and not intent["request"].get("inventory_repair_id")
            for intent in intents
        ):
            raise ValueError("Resolve pending Spot intents before repairing inventory.")
        repairs = [
            intent for intent in intents if intent["request"].get("inventory_repair_id")
        ]
        completed = {
            intent["request"]["inventory_repair_id"] for intent in repairs
            if intent["side"] == "buy" and intent["status"] == "filled"
        }
        for intent in repairs:
            saved_id = intent["request"]["inventory_repair_id"]
            if saved_id != self.repair_id and saved_id not in completed:
                raise ValueError(f"Resolve inventory repair {saved_id} before starting another.")
            if saved_id == self.repair_id and intent["symbol"] != self.symbol:
                raise ValueError("This repair ID belongs to a different asset.")
        return [intent for intent in repairs if intent["request"]["inventory_repair_id"] == self.repair_id]

    def _order(self, info: dict, book: dict, side: str, order: Order) -> Order:
        quantity, _ = normalize_limit_quantity(info, float(order.quantity))
        if quantity != order.quantity:
            raise ValueError("Planned quantity does not match the exchange step.")
        validate_market_notional(info, quantity=quantity, price=float(order.price))
        levels = book["bids" if side == "sell" else "asks"]
        eligible = sum(
            decimal(volume)
            for price, volume in levels
            if (decimal(price) >= order.price if side == "sell" else decimal(price) <= order.price)
        )
        if eligible < quantity:
            raise ValueError(f"Not enough visible liquidity for the bounded {side.upper()} order.")
        return order

    def _execute(
        self, side: str, order: Order, *, target: Decimal, stack: Decimal,
        quote_cap: Decimal, managed_cap: Decimal | None = None,
        attempt: int = 0, previous: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if previous is not None:
            identity = previous["intent_id"]
            status = previous["status"]
        else:
            identity = "ir" + hashlib.sha256(f"{self.repair_id}:{side}:{attempt}".encode()).hexdigest()[:30]
            create_spot_order_intent({
                "intent_id": identity, "client_order_id": identity, "account_key": ACCOUNT,
                "symbol": self.symbol, "asset_symbol": self.asset, "quote_symbol": "USDT",
                "side": side, "source": "manual", "requested_quantity": str(order.quantity),
                "estimated_price": str(order.price), "estimated_quote_value": str(order.notional),
                "inventory_repair_id": self.repair_id, "inventory_repair_target": str(target),
                "inventory_repair_stack": str(stack), "inventory_repair_attempt": attempt,
                "inventory_repair_managed_cap": str(managed_cap) if managed_cap is not None else None,
                "inventory_repair_limit_price": str(order.price), "inventory_repair_quote_cap": str(quote_cap),
                "inventory_repair_fee_rate": str(order.fee_rate), "inventory_repair_max_extra": str(self.max_extra),
            }, path=self.path)
            status = "previewed"
        if status == "previewed":
            claimed = update_spot_order_intent(identity, {"status": "queueing"}, expected_statuses={"previewed"}, path=self.path)
            if claimed is None:
                raise RuntimeError("Inventory repair order already claimed; rerun with the same repair ID.")
        return self.executor.execute(identity)

    def run(self, *, apply: bool = False, retry_buy: bool = False) -> dict[str, Any]:
        intents = self._intents()
        sale = next((intent for intent in intents if intent["side"] == "sell"), None)
        buy = max(
            (intent for intent in intents if intent["side"] == "buy"),
            key=lambda intent: intent["request"]["inventory_repair_attempt"], default=None,
        )
        for intent in (sale, buy):
            if intent and intent["status"] == "partially_filled":
                raise ValueError(f"{intent['side'].upper()} settled only partially; reconcile the fill before proceeding.")
            if intent and intent["status"] not in {"previewed", "queueing", "queued", "filled", "failed", "rejected"}:
                if not apply:
                    return {"status": "reconciliation_required", "repair_id": self.repair_id,
                            "intent_id": intent["intent_id"], "intent_status": intent["status"]}
                self.executor.execute(intent["intent_id"])
                return self.run(apply=apply, retry_buy=retry_buy)
        if sale and sale["status"] in {"failed", "rejected"}:
            raise ValueError("The SELL did not settle. This repair ID will not submit another SELL.")
        portfolio, _ = load_portfolio_snapshot(reconcile_quote_legs=False)
        holding = next(
            (row for row in portfolio["holdings"] if row["asset_symbol"] == self.asset and row["quote_symbol"] == "USDT"),
            None,
        )
        if not holding or holding["trading_objective"] != "accumulate_cash":
            raise ValueError("Inventory repair requires an existing Accumulate Cash holding.")
        if holding["open_bargain_count"]:
            raise ValueError("Inventory repair cannot run while this asset has open Bargains.")
        target = decimal(holding["target_quantity"])
        recorded = decimal(holding["quantity"])
        if target <= ZERO or (sale and target != decimal(sale["request"]["inventory_repair_target"])):
            raise ValueError("Missing or changed Target; do not overwrite the policy during a repair.")

        info = self.client.get_symbol_info(self.symbol)
        if not info or info.get("status") != "TRADING":
            raise ValueError("Binance Spot symbol is not trading.")
        filters = {row["filterType"]: row for row in info["filters"]}
        lot = filters["LOT_SIZE"]
        step, min_qty = decimal(lot["stepSize"]), decimal(lot["minQty"])
        tick = decimal(filters["PRICE_FILTER"]["tickSize"])
        minimum = decimal((filters.get("NOTIONAL") or filters["MIN_NOTIONAL"])["minNotional"])
        if min(step, tick, minimum) <= ZERO:
            raise ValueError("The symbol does not have usable quantity, price and notional filters.")
        account = self.client.get_account(recvWindow=5000)
        if account.get("canTrade") is not True:
            raise ValueError("Binance account does not permit Spot trading.")
        balances = {row["asset"]: row for row in account["balances"]}
        base = balances.get(self.asset, {"free": "0", "locked": "0"})
        free_asset = decimal(base["free"])
        locked_asset = decimal(base["locked"])
        if locked_asset > ZERO:
            raise ValueError("Binance has locked units of this asset; resolve the open order first.")
        custody = decimal(holding["binance_quantity"])
        custody_delta = free_asset - custody
        recorded_surplus = decimal(holding.get("inventory_repair_unmanaged_quantity", 0))
        known_surplus = min(max(ZERO, custody_delta), recorded_surplus)
        stack = min(recorded, recorded + custody_delta)
        excess = max(ZERO, stack - target)
        report = {
            "repair_id": self.repair_id, "asset": self.asset, "target": target, "stack": recorded,
            "binance_free": free_asset, "known_unmanaged_surplus": known_surplus, "lot_step": step,
            "unexplained_custody_delta": custody_delta - known_surplus,
        }
        if buy and buy["status"] == "filled":
            result = buy["result"] or {}
            return {**report, "status": "restored" if stack + EPSILON >= target else "buy_filled_below_target",
                    "excess": excess, "buy_order_id": buy["exchange_order_id"],
                    "unmanaged_from_this_buy": decimal(result.get("inventory_repair_unmanaged_quantity", 0))}
        if sale is None and stack + EPSILON >= target:
            return {**report, "status": "already_at_target", "excess": excess}
        if abs(custody_delta - known_surplus) >= step:
            raise ValueError("Unexplained Binance custody variance is at least one lot step; reconcile first.")

        book = self.client.get_order_book(symbol=self.symbol, limit=20)
        if not book.get("bids") or not book.get("asks"):
            raise ValueError("Binance did not return a two-sided order book.")
        bid, ask = decimal(book["bids"][0][0]), decimal(book["asks"][0][0])
        sell_price = align(bid * Decimal("0.99"), tick, up=False)
        buy_price = align(ask * Decimal("1.01"), tick, up=True)
        sell_fee, buy_fee = fees(self.client, self.symbol, decimal(self.executor.strategy_config.estimated_fee_rate))
        spendable = min(
            decimal(portfolio["summary"]["vault_reserve_spendable"]),
            max(ZERO, decimal(balances.get("USDT", {"free": "0"})["free"])
                - decimal(portfolio["summary"]["vault_reserve_committed"])
                - decimal(portfolio["summary"]["vault_reserve_retained"])),
        )
        sale_filled = sale is not None and sale["status"] == "filled"
        if sale_filled:
            sold = sale["result"]
            original = sale["request"]
            commissions = sold.get("commissions") or {}
            actual_proceeds = decimal(sold["executed_quote_quantity"]) - decimal(commissions.get("USDT", 0))
            sold_qty = decimal(sold["executed_quantity"]) + decimal(commissions.get(self.asset, 0))
            if abs(decimal(original["inventory_repair_stack"]) - sold_qty - stack) >= step:
                raise ValueError("Inventory changed after the SELL; reconcile before buying.")
            need = max(ZERO, target - stack)
            quote_cap = min(spendable, actual_proceeds + self.max_extra, actual_proceeds + decimal(original["inventory_repair_max_extra"]))
            sell_order = None
        else:
            if target - stack > self.max_shortfall + EPSILON:
                raise ValueError("Shortfall is above the approved fee-related quantity.")
            sell_qty = align(max(min_qty, minimum * Decimal("1.10") / sell_price), step, up=True)
            if sale is not None:
                if abs(decimal(sale["request"]["inventory_repair_stack"]) - stack) >= EPSILON:
                    raise ValueError("Stack changed after the SELL was prepared; do not submit it.")
                sell_qty = decimal(sale["requested_quantity"])
                sell_price = decimal(sale["request"]["inventory_repair_limit_price"])
            sell_order = self._order(info, book, "sell", Order(sell_qty, sell_price, sell_fee))
            sell_debit = sell_qty * (ONE + sell_fee)
            if sell_debit > min(free_asset, decimal(holding["policy_sellable_quantity"])):
                raise ValueError("Repair SELL could breach the Protected Floor or Binance Free balance.")
            need = target - stack + sell_debit
            quote_cap = sell_order.notional * (ONE - sell_fee) + min(spendable, self.max_extra)

        # Assume the BUY fee may still be charged in the purchased asset, even with BNB enabled.
        buy_qty = align(max(need / (ONE - buy_fee), min_qty, minimum / buy_price), step, up=True)
        attempt = buy["request"]["inventory_repair_attempt"] if buy else 1
        if buy and buy["status"] in {"failed", "rejected"}:
            result = buy["result"] or {}
            rejected_before_submit = result.get("inventory_repair_validation_rejected") is True
            no_execution = result.get("status") in {"EXPIRED", "CANCELED", "REJECTED"} and result.get("executed_quantity") == 0
            if not retry_buy or not (rejected_before_submit or no_execution):
                raise ValueError("The BUY did not settle. Retry with --retry-buy only after confirmed zero execution.")
            buy, attempt = None, attempt + 1
        if buy is not None:
            buy_qty = decimal(buy["requested_quantity"])
            buy_price = decimal(buy["request"]["inventory_repair_limit_price"])
            buy_fee = decimal(buy["request"]["inventory_repair_fee_rate"])
            if buy_qty * (ONE - buy_fee) + EPSILON < need:
                raise ValueError("Existing BUY quantity is no longer sufficient to restore Target.")
        buy_order = self._order(info, book, "buy", Order(buy_qty, buy_price, buy_fee))
        if buy_order.notional * (ONE + buy_fee) > quote_cap:
            raise ValueError("Bounded buyback exceeds Spendable Cash or the approved additional USDT budget.")
        if not apply:
            return {**report, "status": "preview", "sell": vars(sell_order) if sell_order else None,
                    "buy": vars(buy_order), "quote_cap": quote_cap, "buy_attempt": attempt,
                    "managed_buy_cap": max(ZERO, target - recorded + (sell_order.quantity if sell_order else ZERO))}
        if sell_order is not None:
            self._execute("sell", sell_order, target=target, stack=stack, quote_cap=ZERO, previous=sale)
            return self.run(apply=True)
        self._execute(
            "buy", buy_order, target=target, stack=stack, quote_cap=quote_cap, managed_cap=max(ZERO, target - recorded),
            attempt=attempt, previous=buy,
        )
        return self.run(apply=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--repair-id", required=True, help="Keep this same ID across all attempts for this asset.")
    parser.add_argument("--max-shortfall", type=decimal)
    parser.add_argument("--max-extra-usdt", type=decimal)
    parser.add_argument("--reclassify-surplus", type=decimal, metavar="MAX_QUANTITY",
                        help="Move only the exact recorded amount above Target outside the managed Stack; no trade.")
    parser.add_argument("--apply", action="store_true", help="Execute only with the live bot stopped.")
    parser.add_argument("--retry-buy", action="store_true", help="Authorize a new BUY after a confirmed zero-fill BUY.")
    args = parser.parse_args()
    reclassify = args.reclassify_surplus is not None
    if reclassify and (args.max_shortfall is not None or args.max_extra_usdt is not None or args.retry_buy):
        parser.error("Surplus reclassification does not use trading options.")
    if not reclassify and (args.max_shortfall is None or args.max_extra_usdt is None):
        parser.error("Supply --max-shortfall and --max-extra-usdt, or select --reclassify-surplus.")
    if not reclassify and args.apply and os.getenv("SCROOGE_SPOT_EXECUTION_ENABLED", "0").strip().lower() in {
        "", "0", "false", "no", "off",
    }:
        parser.error("Real Binance Spot execution is disabled by the deployment safety switch.")
    path = runtime_db_path().resolve()
    if not path.is_file():
        parser.error(f"Runtime database not found: {path}")
    try:
        client = create_binance_client(os.getenv("BINANCE_API_KEY"), os.getenv("BINANCE_API_SECRET"), ping=False)
        with path.with_suffix(".inventory-repair.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if reclassify:
                report = reclassify_surplus(client, path, asset=args.asset.upper(), repair_id=args.repair_id,
                                            max_surplus=args.reclassify_surplus, apply=args.apply)
            else:
                repair = InventoryRepair(client, path, asset=args.asset.upper(), repair_id=args.repair_id,
                                         max_shortfall=args.max_shortfall, max_extra=args.max_extra_usdt)
                report = repair.run(apply=args.apply, retry_buy=args.retry_buy)
            print(json.dumps(report, indent=2, default=str))
            if report["status"] in {"buy_filled_below_target", "reconciliation_required"}:
                raise SystemExit(2)
    except Exception as exc:
        parser.exit(2, f"Inventory repair {args.repair_id}: {exc}\nInspect or resume with the same repair ID.\n")


if __name__ == "__main__":
    main()
