"""Operator tooling for reconciling confirmed duplicate Binance Spot fills."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from core.binance_retry import create_binance_client
from core.spot_fills import execution_summary
from core.runtime_db import (
    append_portfolio_transaction,
    manual_spot_target_inputs,
    record_manual_spot_target,
    load_spot_order_intent,
    runtime_db_path,
    update_spot_order_intent,
)
from core.spot_accounting import ensure_spot_quote_leg
from core.treasury_ledger import append_treasury_event, project_portfolio_transaction
from ops.repair import guarded_repair


def _number(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return numeric if math.isfinite(numeric) else 0.0


def _fill_transaction(
    intent: dict[str, Any],
    summary: dict[str, Any],
    *,
    role: str,
    side: str,
) -> dict[str, Any]:
    order_id = str(summary.get("order_id") or "").strip()
    quantity = _number(summary.get("executed_quantity"))
    quote_quantity = _number(summary.get("executed_quote_quantity"))
    price = _number(summary.get("average_price"))
    executed_at_ms = int(_number(summary.get("executed_at_ms")))
    if not order_id or quantity <= 0 or quote_quantity <= 0 or price <= 0 or executed_at_ms <= 0:
        raise ValueError("The confirmed Binance fill is missing required execution details.")
    return {
        "transaction_id": f"spot-reconciliation:{intent['intent_id']}:{role}:{order_id}",
        "account_key": intent["account_key"],
        "executed_at": datetime.fromtimestamp(executed_at_ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "tx_type": side,
        "asset_symbol": intent["asset_symbol"],
        "quote_symbol": intent["quote_symbol"],
        "quantity": quantity,
        "price": price,
        "fee_amount": summary.get("fee_amount"),
        "fee_asset": summary.get("fee_asset"),
        "source": "binance_manual",
        "status": "settled",
        "note": (
            "Reconciled an unintended duplicate Binance Spot BUY."
            if role == "duplicate-buy"
            else "Reconciled the Binance Spot SELL that corrected an unintended duplicate BUY."
        ),
        "external_order_id": order_id,
        "custody_location": "binance",
        "spot_order_intent_id": intent["intent_id"],
        "executed_quote_quantity": quote_quantity,
        "commissions": summary.get("commissions") or {},
        "reconciliation_role": role,
        "changes_target": False,
        "uses_protected_cash": False,
    }


def _check_booking(db: sqlite3.Connection, transaction: dict[str, Any], *, booked: bool) -> None:
    """Binance order IDs are scoped to a pair, not to a local intent or ledger ID."""
    key = (transaction["account_key"], transaction["asset_symbol"], transaction["quote_symbol"],
           transaction["external_order_id"])
    if db.execute(
        """SELECT 1 FROM spot_order_intents WHERE account_key = ? AND asset_symbol = ?
           AND quote_symbol = ? AND exchange_order_id = ? AND venue = 'binance' LIMIT 1""", key,
    ).fetchone():
        raise ValueError("This Binance order already belongs to a Spot intent.")
    rows = db.execute(
        """SELECT transaction_id, tx_type, status, quantity FROM portfolio_transactions
           WHERE account_key = ? AND asset_symbol = ? AND quote_symbol = ? AND external_order_id = ?""", key,
    ).fetchall()
    tx_id = transaction["transaction_id"]
    if booked:
        if (len(rows) != 1 or rows[0]["transaction_id"] != tx_id or rows[0]["status"] != "settled"
                or rows[0]["tx_type"] != transaction["tx_type"]
                or not math.isclose(rows[0]["quantity"], transaction["quantity"], rel_tol=0, abs_tol=1e-8)):
            raise ValueError("Expected exactly one matching settled transaction for this Binance order.")
    elif rows or db.execute(
        "SELECT 1 FROM portfolio_transactions WHERE transaction_id IN (?, ?)", (tx_id, f"{tx_id}:quote"),
    ).fetchone():
        raise ValueError("This Binance order or its reconciliation is already in the ledger.")


def _persist_fill_transaction(transaction: dict[str, Any], path: sqlite3.Connection) -> dict[str, Any]:
    persisted = append_portfolio_transaction(transaction, path=path)
    if ensure_spot_quote_leg(persisted, path=path, existing_ids=set()) is None:
        raise ValueError("Cannot settle this repair without its matching quote leg.")
    project_portfolio_transaction(persisted, path=path)
    return persisted


def _duplicate_summary(intent: dict[str, Any]) -> dict[str, Any]:
    result = intent.get("result") if isinstance(intent.get("result"), dict) else {}
    reconciliation = result.get("reconciliation") if isinstance(result.get("reconciliation"), dict) else {}
    summary = reconciliation.get("duplicate_fill")
    if not isinstance(summary, dict):
        summary = result
    if not isinstance(summary, dict):
        raise ValueError("The intent does not contain a confirmed duplicate fill.")
    return summary


def _primary_result(intent: dict[str, Any], duplicate: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "FILLED",
        "order_id": intent.get("exchange_order_id"),
        "client_order_id": intent.get("client_order_id"),
        "executed_quantity": intent.get("executed_quantity"),
        "executed_quote_quantity": intent.get("executed_quote_quantity"),
        "average_price": intent.get("average_price"),
        "fee_amount": intent.get("fee_amount"),
        "fee_asset": intent.get("fee_asset"),
        "intent_id": intent["intent_id"],
        "requested_quantity": intent.get("requested_quantity"),
        "side": intent.get("side"),
        "asset_symbol": intent.get("asset_symbol"),
        "quote_symbol": intent.get("quote_symbol"),
        "source": intent.get("source"),
        "swing_id": intent.get("swing_id"),
        "treasury_intake": bool((intent.get("request") or {}).get("treasury_intake")),
        "ledger_transaction_id": f"spot-order:{intent['intent_id']}",
        "reconciliation": {
            "reason": "duplicate_exchange_submission",
            "duplicate_fill": duplicate,
            "duplicate_position_status": "open",
        },
    }


@guarded_repair
def register_duplicate_buy(
    intent_id: str,
    *,
    expected_duplicate_order_id: str,
    path: sqlite3.Connection,
    apply: bool,
) -> dict[str, Any]:
    intent = load_spot_order_intent(intent_id, path=path, read_only=True)
    if intent is None:
        raise LookupError("Spot order intent was not found.")
    if intent["side"] != "buy" or intent.get("swing_id"):
        raise ValueError("Only a standalone duplicate BUY can use this reconciliation.")
    reconciliation = (intent.get("result") or {}).get("reconciliation") or {}
    if reconciliation.get("duplicate_position_status") in {"adopted", "closed"}:
        raise ValueError("This duplicate BUY reconciliation is already resolved.")
    if intent["status"] not in {"accounting_error", "fill_confirmed", "accounting_updated", "filled"}:
        raise ValueError("The intent is not ready for duplicate reconciliation.")

    duplicate = _duplicate_summary(intent)
    duplicate_order_id = str(duplicate.get("order_id") or "").strip()
    primary_order_id = str(intent.get("exchange_order_id") or "").strip()
    if duplicate_order_id != str(expected_duplicate_order_id).strip():
        raise ValueError("The duplicate order ID does not match the confirmed intent result.")
    if not primary_order_id or duplicate_order_id == primary_order_id:
        raise ValueError("The intent does not prove two distinct Binance orders.")
    if str(duplicate.get("status") or "").upper() != "FILLED":
        raise ValueError("The duplicate Binance order is not confirmed FILLED.")

    transaction = _fill_transaction(intent, duplicate, role="duplicate-buy", side="buy")
    replay = reconciliation.get("duplicate_position_status") == "open"
    _check_booking(path, transaction, booked=replay)
    report = {
        "action": "register_duplicate_buy",
        "account_key": intent["account_key"],
        "symbol": intent["symbol"],
        "intent_updated_at_ms": intent["updated_at_ms"],
        "commissions": transaction["commissions"],
        "executed_at": transaction["executed_at"],
        "apply": apply,
        "intent_id": intent_id,
        "primary_order_id": primary_order_id,
        "duplicate_order_id": duplicate_order_id,
        "quantity": transaction["quantity"],
        "quote_debit": transaction["executed_quote_quantity"] + _number(
            transaction["commissions"].get(intent["quote_symbol"])
        ),
        "transaction_id": transaction["transaction_id"],
        "target_change": 0.0,
        "protected_cash_change": 0.0,
    }
    if replay:
        return {**report, "idempotent_replay": True}
    if not apply:
        return report

    persisted = _persist_fill_transaction(transaction, path)
    result = _primary_result(intent, duplicate)
    updated = update_spot_order_intent(
        intent_id,
        {"status": "filled", "error": None, "result_json": result},
        expected_statuses={"accounting_error", "fill_confirmed", "accounting_updated", "filled"},
        path=path,
    )
    if updated is None:
        raise RuntimeError("The intent changed while the duplicate BUY was being reconciled.")
    report["persisted_transaction_id"] = persisted["transaction_id"]
    report["intent_status"] = updated["status"]
    return report


@guarded_repair
def register_corrective_sell(
    intent_id: str,
    sell_summary: dict[str, Any],
    *,
    path: sqlite3.Connection,
    apply: bool,
) -> dict[str, Any]:
    intent = load_spot_order_intent(intent_id, path=path, read_only=True)
    if intent is None:
        raise LookupError("Spot order intent was not found.")
    duplicate = _duplicate_summary(intent)
    reconciliation = (intent.get("result") or {}).get("reconciliation") or {}
    if reconciliation.get("duplicate_position_status") == "adopted":
        raise ValueError("The duplicate BUY was adopted into Target; a later SELL must be handled as a manual trade.")
    if reconciliation.get("duplicate_position_status") not in {"open", "closed"}:
        raise ValueError("Register the duplicate BUY before its corrective SELL.")
    if intent["status"] != "filled":
        raise ValueError("The duplicate BUY intent is not settled.")
    if str(sell_summary.get("status") or "").upper() != "FILLED":
        raise ValueError("The corrective Binance SELL is not confirmed FILLED.")
    duplicate_quantity = _number(duplicate.get("executed_quantity"))
    sold_quantity = _number(sell_summary.get("executed_quantity"))
    if abs(duplicate_quantity - sold_quantity) > max(1e-8, duplicate_quantity * 1e-8):
        raise ValueError("The corrective SELL quantity must exactly match the duplicate BUY quantity.")
    if int(_number(sell_summary.get("executed_at_ms"))) <= int(_number(duplicate.get("executed_at_ms"))):
        raise ValueError("The corrective SELL must execute after the duplicate BUY.")

    transaction = _fill_transaction(intent, sell_summary, role="corrective-sell", side="sell")
    _check_booking(path, _fill_transaction(intent, duplicate, role="duplicate-buy", side="buy"), booked=True)
    commissions = sell_summary.get("commissions") if isinstance(sell_summary.get("commissions"), dict) else {}
    quote_fee = _number(commissions.get(intent["quote_symbol"]))
    duplicate_commissions = duplicate.get("commissions") if isinstance(duplicate.get("commissions"), dict) else {}
    duplicate_quote_fee = _number(duplicate_commissions.get(intent["quote_symbol"]))
    quote_cost = _number(duplicate.get("executed_quote_quantity")) + duplicate_quote_fee
    quote_return = _number(sell_summary.get("executed_quote_quantity")) - quote_fee
    duplicate_average_price = _number(duplicate.get("average_price"))
    sell_average_price = _number(sell_summary.get("average_price"))
    report = {
        "action": "register_corrective_sell",
        "account_key": intent["account_key"],
        "symbol": intent["symbol"],
        "intent_updated_at_ms": intent["updated_at_ms"],
        "commissions": transaction["commissions"],
        "executed_at": transaction["executed_at"],
        "apply": apply,
        "intent_id": intent_id,
        "duplicate_order_id": str(duplicate.get("order_id") or ""),
        "corrective_order_id": str(sell_summary.get("order_id") or ""),
        "quantity": sold_quantity,
        "quote_cost": quote_cost,
        "quote_return": quote_return,
        "realized_quote_result": quote_return - quote_cost,
        "duplicate_average_price": duplicate_average_price,
        "sell_average_price": sell_average_price,
        "sold_below_entry": sell_average_price < duplicate_average_price,
        "transaction_id": transaction["transaction_id"],
        "target_change": 0.0,
        "protected_cash_change": 0.0,
    }
    if reconciliation.get("duplicate_position_status") == "closed":
        previous = reconciliation.get("corrective_fill") or {}
        if str(previous.get("order_id")) != report["corrective_order_id"]:
            raise ValueError("A different corrective SELL is already registered.")
        _check_booking(path, transaction, booked=True)
        return {**report, "idempotent_replay": True}
    _check_booking(path, transaction, booked=False)
    if not apply:
        return report

    persisted = _persist_fill_transaction(transaction, path)
    result = dict(intent.get("result") or _primary_result(intent, duplicate))
    next_reconciliation = dict(result.get("reconciliation") or {})
    next_reconciliation.update(
        {
            "reason": "duplicate_exchange_submission",
            "duplicate_fill": duplicate,
            "duplicate_position_status": "closed",
            "corrective_fill": sell_summary,
            "realized_quote_result": quote_return - quote_cost,
        }
    )
    result["reconciliation"] = next_reconciliation
    updated = update_spot_order_intent(
        intent_id,
        {"status": "filled", "error": None, "result_json": result},
        expected_statuses={"filled"},
        path=path,
    )
    if updated is None:
        raise RuntimeError("The intent changed while the corrective SELL was being reconciled.")
    report["persisted_transaction_id"] = persisted["transaction_id"]
    report["intent_status"] = updated["status"]
    return report


def _validate_cancelled_sell(
    cancelled_sell: dict[str, Any],
    *,
    expected_sell_order_id: str,
    symbol: str,
    duplicate_quantity: float,
    duplicate_executed_at_ms: int,
) -> None:
    try:
        executed_quantity = Decimal(str(cancelled_sell.get("executedQty")))
        original_quantity = Decimal(str(cancelled_sell.get("origQty")))
        sell_time = int(cancelled_sell.get("time"))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("Binance did not return the required corrective SELL details.") from exc
    if (
        str(cancelled_sell.get("orderId")) != expected_sell_order_id
        or cancelled_sell.get("symbol") != symbol
        or cancelled_sell.get("side") != "SELL"
        or cancelled_sell.get("status") != "CANCELED"
        or not executed_quantity.is_finite()
        or executed_quantity != 0
        or not original_quantity.is_finite()
        or original_quantity != Decimal(str(duplicate_quantity))
        or sell_time <= duplicate_executed_at_ms
    ):
        raise ValueError("Expected a matching corrective SELL canceled by the operator with zero fills.")


def _adopt_target(
    connection: sqlite3.Connection,
    normalized_intent: str,
    normalized_transaction: str,
    *,
    cancelled_corrective_order_id: str | None,
    confirm_sell_cancelled_unfilled: bool,
    apply: bool,
) -> dict[str, Any]:
    inputs = manual_spot_target_inputs(
        connection, normalized_intent, normalized_transaction, allow_treasury_intake=True,
    )
    if inputs is None:
        raise ValueError("Only a standalone manual duplicate BUY can be added to Target.")
    intent, transaction = inputs
    transaction_payload = json.loads(transaction["payload_json"])
    settled_quantity = float(transaction["quantity"])
    existing = connection.execute(
        "SELECT * FROM spot_manual_target_ratchets WHERE intent_id = ?", (normalized_intent,),
    ).fetchone()
    result = json.loads(intent["result_json"] or "{}")
    reconciliation = result.get("reconciliation") or {}
    duplicate = reconciliation.get("duplicate_fill") or {}
    duplicate_id = str(duplicate.get("order_id") or "")
    if (
        intent["status"] != "filled"
        or intent["side"] != "buy"
        or not duplicate_id
        or duplicate.get("status") != "FILLED"
        or duplicate_id == str(intent["exchange_order_id"])
        or duplicate_id != str(transaction["external_order_id"])
        or normalized_transaction != f"spot-reconciliation:{normalized_intent}:duplicate-buy:{duplicate_id}"
        or transaction_payload.get("reconciliation_role") != "duplicate-buy"
        or not math.isclose(settled_quantity, float(duplicate["executed_quantity"]), rel_tol=0, abs_tol=1e-8)
    ):
        raise ValueError("The transaction is not the confirmed, registered duplicate BUY.")
    commissions = transaction_payload.get("commissions") or {}
    if commissions.get(intent["asset_symbol"]) or transaction["fee_asset"] == intent["asset_symbol"]:
        raise ValueError("A duplicate BUY with a base-asset fee requires separate reconciliation.")
    if existing is not None:
        if (
            existing["transaction_id"] == normalized_transaction
            and reconciliation.get("duplicate_position_status") == "adopted"
            and reconciliation.get("cancelled_corrective_order_id") == cancelled_corrective_order_id
        ):
            return {**dict(existing), "idempotent_replay": True}
        raise ValueError("The intent already has a different Target settlement.")
    if reconciliation.get("duplicate_position_status") != "open":
        raise ValueError("Only an open duplicate reconciliation can be adopted.")
    prefix = f"spot-reconciliation:{normalized_intent}:corrective-sell:"
    corrective = connection.execute(
        "SELECT 1 FROM portfolio_transactions WHERE substr(transaction_id, 1, ?) = ? LIMIT 1",
        (len(prefix), prefix),
    ).fetchone()
    quote_leg = connection.execute(
        "SELECT * FROM portfolio_transactions WHERE transaction_id = ?",
        (f"{normalized_transaction}:quote",),
    ).fetchone()
    if corrective is not None:
        raise ValueError("A corrective SELL is already registered in the ledger.")
    if (
        quote_leg is None or quote_leg["status"] != "settled" or quote_leg["tx_type"] != "sell"
        or quote_leg["account_key"] != intent["account_key"] or quote_leg["asset_symbol"] != intent["quote_symbol"]
        or not math.isclose(
            float(quote_leg["quantity"]),
            float(transaction_payload["executed_quote_quantity"]) + float(commissions.get(intent["quote_symbol"]) or 0),
            rel_tol=0, abs_tol=1e-8,
        )
    ):
        raise ValueError("The original quote debit is missing or does not match the duplicate BUY.")
    ratchet = record_manual_spot_target(connection, intent, transaction, apply=apply)
    if apply:
        reconciliation.update({
            "duplicate_position_status": "adopted",
            "cancelled_corrective_order_id": cancelled_corrective_order_id,
            "corrective_sell_confirmation": "operator" if confirm_sell_cancelled_unfilled else "binance",
        })
        result["reconciliation"] = reconciliation
        connection.execute(
            "UPDATE spot_order_intents SET result_json = ?, updated_at_ms = ? WHERE intent_id = ?",
            (json.dumps(result, sort_keys=True), int(datetime.now(UTC).timestamp() * 1000), normalized_intent),
        )
    return ratchet


@guarded_repair
def adopt_duplicate_buy(
    intent_id: str,
    cancelled_sell: dict[str, Any] | None = None,
    *,
    expected_sell_order_id: str | None = None,
    confirm_sell_cancelled_unfilled: bool = False,
    path: sqlite3.Connection,
    apply: bool,
) -> dict[str, Any]:
    if confirm_sell_cancelled_unfilled and (cancelled_sell is not None or expected_sell_order_id is not None):
        raise ValueError("Choose either operator confirmation or Binance verification, not both.")
    intent = load_spot_order_intent(intent_id, path=path, read_only=True)
    if intent is None:
        raise LookupError("Spot order intent was not found.")
    duplicate = _duplicate_summary(intent)
    transaction = _fill_transaction(intent, duplicate, role="duplicate-buy", side="buy")
    _check_booking(path, transaction, booked=True)
    if not confirm_sell_cancelled_unfilled:
        if cancelled_sell is None or not expected_sell_order_id:
            raise ValueError("Provide the verified corrective SELL or explicitly confirm its cancellation with zero fills.")
        _validate_cancelled_sell(
            cancelled_sell,
            expected_sell_order_id=expected_sell_order_id,
            symbol=intent["symbol"],
            duplicate_quantity=transaction["quantity"],
            duplicate_executed_at_ms=int(duplicate["executed_at_ms"]),
        )

    ratchet = _adopt_target(
        path,
        intent_id,
        transaction["transaction_id"],
        cancelled_corrective_order_id=expected_sell_order_id,
        confirm_sell_cancelled_unfilled=confirm_sell_cancelled_unfilled,
        apply=apply,
    )
    sell_confirmation = {
        "cancelled_corrective_order_id": expected_sell_order_id,
        "corrective_sell_confirmation": "operator" if confirm_sell_cancelled_unfilled else "binance",
    }
    if apply:
        append_treasury_event(
            code="treasury_duplicate_buy_adopted",
            message=f"Added the previously booked {transaction['quantity']:g} {intent['asset_symbol']} BUY to Target. "
            "No new trade or cash movement.",
            source_ref=f"{transaction['transaction_id']}:adopted",
            context={"intent_id": intent_id, **sell_confirmation, **ratchet},
            path=path,
        )
    return {
        "action": "adopt_duplicate_buy",
        "account_key": intent["account_key"],
        "symbol": intent["symbol"],
        "intent_updated_at_ms": intent["updated_at_ms"],
        "apply": apply,
        "intent_id": intent_id,
        "asset_symbol": intent["asset_symbol"],
        "duplicate_order_id": duplicate["order_id"],
        **sell_confirmation,
        "original_quote_quantity": transaction["executed_quote_quantity"],
        "stack_change": 0.0,
        "quote_change": 0.0,
        **ratchet,
    }


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--apply", metavar="PREVIEW_ID", help="Apply the reviewed preview; default is dry-run.")
    parser.add_argument("--use-bot-keys", action="store_true", help="Use bot credentials only for Binance order checks.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    duplicate = subparsers.add_parser("register-duplicate-buy")
    duplicate.add_argument("--intent-id", required=True)
    duplicate.add_argument("--duplicate-order-id", required=True)

    correction = subparsers.add_parser("register-corrective-sell")
    correction.add_argument("--intent-id", required=True)
    correction.add_argument("--order-id", required=True)
    adoption = subparsers.add_parser("adopt-duplicate-buy")
    adoption.add_argument("--intent-id", required=True)
    sell_verification = adoption.add_mutually_exclusive_group(required=True)
    sell_verification.add_argument("--sell-order-id")
    sell_verification.add_argument(
        "--confirm-sell-cancelled-unfilled",
        action="store_true",
        help="Confirm the corrective SELL was canceled with zero fills without querying Binance.",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    verify_order = args.command == "register-corrective-sell" or (
        args.command == "adopt-duplicate-buy" and args.sell_order_id is not None
    )
    if verify_order and not args.use_bot_keys:
        raise ValueError("Order verification requires ops-binance or explicit --use-bot-keys.")
    if args.use_bot_keys and not verify_order:
        raise ValueError("This repair needs no Binance keys. Use ops repair spot instead.")
    path = args.db_path or runtime_db_path()
    options = {"path": path, "apply": args.apply is not None, "preview_id": args.apply}
    if args.command == "register-duplicate-buy":
        report = register_duplicate_buy(
            args.intent_id,
            expected_duplicate_order_id=args.duplicate_order_id,
            **options,
        )
    elif args.command == "adopt-duplicate-buy" and args.confirm_sell_cancelled_unfilled:
        report = adopt_duplicate_buy(
            args.intent_id, confirm_sell_cancelled_unfilled=True, **options,
        )
    else:
        intent = load_spot_order_intent(args.intent_id, path=path, read_only=True)
        if intent is None:
            raise LookupError("Spot order intent was not found.")
        key = os.getenv("BINANCE_API_KEY")
        secret = os.getenv("BINANCE_API_SECRET")
        if key is None and secret is None:
            values = dotenv_values(".env")
            key, secret = values.get("BINANCE_API_KEY"), values.get("BINANCE_API_SECRET")
        if not key or not secret:
            raise ValueError("Missing Binance bot credentials for order verification.")
        client = create_binance_client(key, secret, ping=False)
        if args.command == "adopt-duplicate-buy":
            order = client.get_order(symbol=intent["symbol"], orderId=args.sell_order_id, recvWindow=5000)
            report = adopt_duplicate_buy(
                args.intent_id, order, expected_sell_order_id=args.sell_order_id, **options,
            )
        else:
            order = client.get_order(symbol=intent["symbol"], orderId=args.order_id, recvWindow=5000)
            if order.get("symbol") != intent["symbol"] or str(order.get("orderId")) != args.order_id:
                raise ValueError("The Binance SELL does not match the requested symbol and order ID.")
            if str(order.get("side") or "").upper() != "SELL":
                raise ValueError("The corrective Binance order must be a SELL.")
            if order.get("status") != "FILLED":
                raise ValueError("The corrective Binance SELL is not confirmed FILLED.")
            summary = execution_summary(client, intent["symbol"], order)
            if (not summary["fills"] or any(not fill["trade_id"] for fill in summary["fills"])
                    or not math.isclose(summary["executed_quantity"], _number(order.get("executedQty")), rel_tol=0, abs_tol=1e-8)
                    or not math.isclose(summary["executed_quote_quantity"], _number(order.get("cummulativeQuoteQty")), rel_tol=0, abs_tol=1e-8)):
                raise ValueError("Missing or incomplete Binance trade history for the corrective SELL.")
            report = register_corrective_sell(args.intent_id, summary, **options)
    return report
