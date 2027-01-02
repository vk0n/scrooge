from __future__ import annotations

import os
import threading
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from bot.spot_account import normalize_spot_account_snapshot
from core.fee_fuel import (
    FUEL_ACCOUNT,
    FUEL_EXPENSE_SOURCE,
    is_fee_fuel_order,
    parse_budget,
    record_order_fees,
    record_top_up,
    spendable_for_fuel,
)
from core.runtime_db import (
    apply_manual_spot_target_ratchet,
    apply_spot_accumulation_target_ratchet,
    apply_spot_swing_cash_retention,
    apply_spot_swing_target_ratchet,
    append_portfolio_transaction,
    append_spot_swing_execution,
    ensure_portfolio_asset_policies,
    consume_portfolio_retained_cash,
    list_portfolio_transactions,
    list_spot_order_intents,
    list_spot_swing_executions,
    load_spot_order_intent,
    load_spot_swing,
    runtime_db_transaction,
    save_exchange_account_snapshot,
    update_spot_order_intent,
)
from core.spot_accounting import ensure_spot_quote_leg
from core.spot_buyback import buyback_quantity, execution_trigger
from core.spot_fills import execution_summary as _execution_summary
from core.spot_fills import finite_float as _as_float
from core.spot_execution_rules import (
    as_decimal,
    cleanup_buy_limit,
    format_decimal as _format_decimal,
    validate_strategy_order_candidate as _validate_strategy_candidate,
)
from core.spot_progression import ProgressiveSwingConfig
from core.spot_swing import calculate_sell_origin_committed_quote, calculate_swing_economics
from core.spot_waiter_cleanup import is_cleanup_reason
from core.spot_ledger import project_portfolio_transaction
from core.spot_control import spot_entries


class SpotOrderUncertainError(RuntimeError):
    pass


class SpotOrderAccountingError(RuntimeError):
    pass


class SpotOrderRejectedError(RuntimeError):
    pass


class SpotOrderValidationError(ValueError):
    """A deterministic pre-submission rejection; Binance cannot have accepted the order."""


class SpotOrderExecutionInProgressError(RuntimeError):
    """Another worker already owns this intent's submission path."""


def _balance_map(account: dict[str, Any]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for item in account.get("balances", []):
        if not isinstance(item, dict):
            continue
        asset = str(item.get("asset") or "").strip().upper()
        free = _as_float(item.get("free"))
        locked = _as_float(item.get("locked"))
        if asset and free is not None and locked is not None:
            output[asset] = {"free": free, "locked": locked, "total": free + locked}
    return output


class SpotOrderExecutor:
    _PREFLIGHT_SYMBOL_INFO_TTL_SECONDS = 300.0

    def __init__(
        self,
        client: Any,
        *,
        logger: Any,
        db_path: Path | None = None,
        strategy_config: ProgressiveSwingConfig | None = None,
    ) -> None:
        self.client = client
        self.logger = logger
        self.db_path = db_path
        self.strategy_config = strategy_config or ProgressiveSwingConfig()
        # Commands and signal recovery run on separate threads in the live bot.
        # Serializing execution prevents both paths from submitting the same intent.
        self._execution_lock = threading.RLock()
        self._preflight_symbol_info: dict[str, tuple[float, dict[str, Any]]] = {}

    def update_strategy_config(self, strategy_config: ProgressiveSwingConfig) -> None:
        self.strategy_config = strategy_config

    def _cached_preflight_symbol_info(self, symbol: str) -> dict[str, Any] | None:
        now = time.monotonic()
        cached = self._preflight_symbol_info.get(symbol)
        if cached is not None and now - cached[0] < self._PREFLIGHT_SYMBOL_INFO_TTL_SECONDS:
            return cached[1]
        symbol_info = self.client.get_symbol_info(symbol)
        if isinstance(symbol_info, dict):
            self._preflight_symbol_info[symbol] = (now, symbol_info)
        return symbol_info

    def preflight_strategy_candidate(
        self,
        *,
        asset_symbol: str,
        quote_symbol: str,
        side: str,
        action_type: str,
        requested_quantity: float,
        market_price: float,
        trading_objective: str,
        initial_goal: float | None = None,
        minimum_opening_price_exclusive: float | None = None,
        maximum_opening_price_exclusive: float | None = None,
    ) -> dict[str, Any]:
        """Return the verified filters after the original candidate passes preflight."""
        asset = str(asset_symbol or "").strip().upper()
        quote = str(quote_symbol or "").strip().upper()
        symbol = f"{asset}{quote}"
        symbol_info = self._cached_preflight_symbol_info(symbol)
        if not isinstance(symbol_info, dict) or str(symbol_info.get("status") or "").upper() != "TRADING":
            raise SpotOrderValidationError("This Binance Spot symbol is not currently trading.")
        if str(symbol_info.get("baseAsset") or "").upper() != asset:
            raise SpotOrderValidationError(
                "Binance symbol base asset does not match the Treasury candidate."
            )
        if str(symbol_info.get("quoteAsset") or "").upper() != quote:
            raise SpotOrderValidationError(
                "Binance symbol quote asset does not match the Treasury candidate."
            )
        try:
            _validate_strategy_candidate(
                symbol_info,
                requested_quantity=requested_quantity,
                market_price=market_price,
                side=side,
                action_type=action_type,
                minimum_opening_price_exclusive=minimum_opening_price_exclusive,
                maximum_opening_price_exclusive=maximum_opening_price_exclusive,
                trading_objective=trading_objective,
                close_profit_pct=self.strategy_config.close_profit_pct if initial_goal is None else initial_goal,
                estimated_fee_rate=self.strategy_config.estimated_fee_rate,
            )
        except ValueError as exc:
            raise SpotOrderValidationError(str(exc)) from exc
        return symbol_info

    def _refresh_account(self) -> dict[str, Any]:
        account = self.client.get_account(recvWindow=5000)
        snapshot = normalize_spot_account_snapshot(account)
        save_exchange_account_snapshot(snapshot, path=self.db_path)
        return account

    def recover_pending(self) -> list[dict[str, Any]]:
        """Resume only previously confirmed work; never invent a new intent."""
        if str(os.getenv("SCROOGE_SPOT_EXECUTION_ENABLED", "0") or "0").strip().lower() in {
            "", "0", "false", "no", "off",
        }:
            return []
        recoverable = list_spot_order_intents(
            statuses={
                "processing",
                "validated",
                "submitted",
                "accepted",
                "fill_confirmed",
                "accounting_error",
                "accounting_updated",
                "uncertain",
            },
            path=self.db_path,
        )
        outcomes: list[dict[str, Any]] = []
        for intent in recoverable:
            try:
                result = self.execute(intent["intent_id"])
                outcomes.append({"intent_id": intent["intent_id"], "status": "recovered", "result": result})
            except Exception as exc:  # noqa: BLE001
                self.logger.error(
                    "spot_order_recovery_failed intent_id=%s prior_status=%s error=%s",
                    intent["intent_id"],
                    intent["status"],
                    exc,
                )
                outcomes.append({"intent_id": intent["intent_id"], "status": "unresolved", "error": str(exc)})
        return outcomes

    def _safe_error_state(
        self,
        intent_id: str,
        updates: dict[str, Any],
        *,
        expected_statuses: set[str],
    ) -> None:
        try:
            update_spot_order_intent(
                intent_id,
                updates,
                expected_statuses=expected_statuses,
                path=self.db_path,
            )
        except OSError as persist_error:
            self.logger.error(
                "spot_order_error_state_persist_failed intent_id=%s status=%s error=%s",
                intent_id,
                updates.get("status"),
                persist_error,
            )

    def _submit(
        self,
        intent: dict[str, Any],
        order_amount: Decimal,
        *,
        limit_price: Decimal | None = None,
    ) -> dict[str, Any]:
        params = {
            "symbol": intent["symbol"],
            "side": intent["side"].upper(),
            "type": "LIMIT" if limit_price is not None else "MARKET",
            "newClientOrderId": intent["client_order_id"],
            "newOrderRespType": "FULL",
            "recvWindow": 5000,
        }
        amount_field = "quoteOrderQty" if is_fee_fuel_order(intent) else "quantity"
        params[amount_field] = _format_decimal(order_amount)
        if limit_price is not None:
            params["timeInForce"] = "FOK"
            params["price"] = _format_decimal(limit_price)
        try:
            response = self.client.create_order(**params)
        except Exception as submit_error:
            try:
                recovered = self.client.get_order(
                    symbol=intent["symbol"],
                    origClientOrderId=intent["client_order_id"],
                )
            except Exception as lookup_error:
                raise SpotOrderUncertainError(
                    "Binance order submission outcome is uncertain; reconcile by client order ID "
                    f"{intent['client_order_id']} before retrying."
                ) from lookup_error
            if not isinstance(recovered, dict):
                raise submit_error
            response = recovered
        if not isinstance(response, dict):
            raise RuntimeError("Binance did not return an order response.")
        return response

    def _validate_for_submission(
        self,
        intent: dict[str, Any],
    ) -> tuple[Decimal, dict[str, Any] | None, Decimal | None]:
        request = intent.get("request") if isinstance(intent.get("request"), dict) else {}
        treasury_intake = bool(request.get("treasury_intake"))
        use_protected_cash = bool(request.get("use_protected_cash"))
        strategy_action_type = str(request.get("strategy_action_type") or "").strip().lower()
        # A previously queued entry still needs permission at submission time.
        # Exchange reconciliation bypasses this new-order validation.
        if intent["source"] == "strategy" and strategy_action_type != "close" and spot_entries(self.db_path)["paused"]:
            raise ValueError("The Treasury is closed to new Bargains and automatic accumulation.")
        treasury_accumulation = (
            intent["source"] == "strategy"
            and not intent.get("swing_id")
            and intent["side"] == "buy"
            and strategy_action_type == "accumulate_asset"
        )
        swing = None
        if intent["source"] == "strategy" and not intent.get("swing_id") and not treasury_accumulation:
            raise ValueError("A standalone Strategy Spot order must be Treasury accumulation.")
        if intent.get("swing_id"):
            swing = load_spot_swing(intent["swing_id"], path=self.db_path)
            if swing is None:
                raise ValueError("The linked Spot order references a missing Swing.")
            if swing["status"] == "closed":
                raise ValueError("A closed Spot Swing cannot accept another linked order.")
            if swing["account_key"] != intent["account_key"]:
                raise ValueError("Spot order and Swing belong to different Treasury accounts.")
            if swing["asset_symbol"] != intent["asset_symbol"] or swing["quote_symbol"] != intent["quote_symbol"]:
                raise ValueError("Spot order and Swing markets do not match.")
            if intent["source"] == "manual" and (use_protected_cash or treasury_intake):
                raise ValueError("Bargain closes cannot use Protected Cash or Treasury intake.")
        account = self._refresh_account()
        if account.get("canTrade") is not True:
            raise ValueError("Binance reports that Spot trading is unavailable for this account.")
        balances = _balance_map(account)
        ticker = self.client.get_symbol_ticker(symbol=intent["symbol"])
        market_price = _as_float(ticker.get("price") if isinstance(ticker, dict) else None)
        if market_price is None or market_price <= 0:
            raise ValueError("Binance did not return a valid Spot market price.")
        symbol_info = self.client.get_symbol_info(intent["symbol"])
        if not isinstance(symbol_info, dict) or str(symbol_info.get("status") or "").upper() != "TRADING":
            raise ValueError("This Binance Spot symbol is not currently trading.")
        if str(symbol_info.get("baseAsset") or "").upper() != intent["asset_symbol"]:
            raise ValueError("Binance symbol base asset does not match the Treasury intent.")
        if str(symbol_info.get("quoteAsset") or "").upper() != intent["quote_symbol"]:
            raise ValueError("Binance symbol quote asset does not match the Treasury intent.")
        if is_fee_fuel_order(intent):
            return self._validate_fee_fuel(intent, symbol_info, balances), None, None
        minimum_opening_price = _as_float(request.get("minimum_opening_price_exclusive"))
        maximum_opening_price = _as_float(request.get("maximum_opening_price_exclusive"))
        quantity, limit_price = _validate_strategy_candidate(
            symbol_info,
            requested_quantity=intent["requested_quantity"],
            market_price=market_price,
            side=intent["side"],
            action_type=strategy_action_type,
            minimum_opening_price_exclusive=minimum_opening_price,
            maximum_opening_price_exclusive=maximum_opening_price,
            trading_objective=(
                str(swing.get("trading_objective") or "")
                if swing is not None
                else ""
            ),
            close_profit_pct=((swing or {}).get("reference_state") or {}).get(
                "initial_goal", self.strategy_config.close_profit_pct
            ),
            estimated_fee_rate=self.strategy_config.estimated_fee_rate,
        )
        validation_price = float(limit_price) if limit_price is not None else market_price
        from api.services.portfolio_service import load_portfolio_snapshot

        portfolio, _ = load_portfolio_snapshot()
        holding = next(
            (
                item
                for item in portfolio["holdings"]
                if item["asset_symbol"] == intent["asset_symbol"]
                and item["quote_symbol"] == intent["quote_symbol"]
            ),
            None,
        )
        if treasury_intake and holding is not None:
            raise ValueError(
                f"{intent['asset_symbol']} entered the Treasury after preview. Use its Binance custody Trade action."
            )
        if holding is None and not (treasury_intake and intent["source"] == "manual" and intent["side"] == "buy"):
            raise ValueError("Treasury asset disappeared before execution.")
        if treasury_accumulation and holding.get("trading_objective") != "accumulate_asset":
            raise ValueError("Treasury accumulation objective changed before execution.")
        quantity_float = float(quantity)
        if intent["side"] == "sell":
            if holding is None:
                raise ValueError("A real Spot sell requires an existing Treasury holding.")
            exchange_free = balances.get(intent["asset_symbol"], {}).get("free", 0.0)
            if quantity_float > exchange_free + 0.00000001:
                raise ValueError("Sell rejected because Binance free balance changed after preview.")
            standalone_manual_order = intent["source"] == "manual" and not intent.get("swing_id")
            if not standalone_manual_order:
                immediate = _as_float(holding.get("immediately_sellable_quantity")) or 0.0
                projected = (_as_float(holding.get("quantity")) or 0.0) - quantity_float
                protected_floor = _as_float(holding.get("protected_floor_quantity")) or 0.0
                if quantity_float > immediate + 0.00000001:
                    raise ValueError(
                        f"Sell rejected: only {immediate:.8f} {intent['asset_symbol']} is immediately sellable."
                    )
                if projected < protected_floor - 0.00000001:
                    raise ValueError("Sell rejected because it would breach the Protected Floor.")
        else:
            quote_free = balances.get(intent["quote_symbol"], {}).get("free", 0.0)
            estimated_fee_rate = self.strategy_config.estimated_fee_rate
            required_quote = quantity_float * validation_price * (1.0 + estimated_fee_rate)
            if required_quote > quote_free + 0.00000001:
                raise ValueError("Buy rejected because Binance USDT balance changed after preview.")
            free_reserve = _as_float(
                portfolio["summary"].get(
                    "vault_reserve_spendable",
                    portfolio["summary"].get("vault_reserve_available"),
                )
            ) or 0.0
            retained_reserve = _as_float(portfolio["summary"].get("vault_reserve_retained")) or 0.0
            if intent["source"] == "manual":
                committed_pool = _as_float(portfolio["summary"].get("vault_reserve_committed")) or 0.0
                exchange_spendable = max(0.0, quote_free - retained_reserve - committed_pool)
                free_reserve = exchange_spendable
            nonprotected_budget = free_reserve
            if treasury_accumulation:
                if required_quote > free_reserve + 0.00000001:
                    raise ValueError(
                        "Treasury accumulation rejected because Free Vault Reserve changed after preview."
                    )
            elif swing is not None and swing.get("origin_side") == "sell":
                economics = calculate_swing_economics(
                    swing,
                    list_spot_swing_executions(swing["swing_id"], path=self.db_path),
                )
                reason = request.get("reason") if isinstance(request.get("reason"), dict) else {}
                committed = calculate_sell_origin_committed_quote(swing, economics)
                manual = intent["source"] == "manual"
                if manual:
                    # Old manual previews authorized a different order and funding model.
                    if (reason.get("action_type") != "close" or reason.get("close_reason") != "manual"
                            or reason.get("committed_budget") != committed
                            or reason.get("remaining_quantity") != economics["remaining_quantity"]):
                        raise ValueError("Bargain funding changed. Review a fresh close preview.")
                    gap = (holding.get("recovery") or {}).get("gap", 0.0)
                    maximum = buyback_quantity(swing, economics, market_price, committed, estimated_fee_rate, gap)
                    if float(quantity) > maximum + 1e-12:
                        raise ValueError("Price or recovery changed. Review a fresh close preview.")
                if manual or reason.get("buyback") or is_cleanup_reason(reason.get("close_reason")):
                    snapshot = reason.get("buyback")
                    if snapshot:
                        trigger = execution_trigger(snapshot, economics["weighted_opening_price"])
                        if trigger is None or snapshot != swing["reference_state"].get("buyback") or market_price > trigger:
                            raise ValueError("Buyback conditions changed before execution.")
                    quantity, limit_price = cleanup_buy_limit(
                        symbol_info, quantity, committed, estimated_fee_rate, market_price
                    )
                    if snapshot and float(limit_price) > trigger:
                        limit_price = Decimal(str(market_price))
                    required_quote = float(quantity * limit_price) * (1 + estimated_fee_rate)
                    if required_quote > quote_free + 1e-8:
                        raise ValueError("Buyback exceeds Binance free USDT.")
                if required_quote > committed + 0.00000001:
                    raise ValueError("Buy close rejected because it would spend another Bargain's committed cash.")
            else:
                buy_budget = nonprotected_budget + (
                    retained_reserve if intent["source"] == "manual" and use_protected_cash else 0.0
                )
                if required_quote > buy_budget + 0.00000001:
                    hint = (
                        " Authorize Protected Cash for this manual buy."
                        if intent["source"] == "manual" and not use_protected_cash and retained_reserve > 0
                        else ""
                    )
                    raise ValueError(f"Buy exceeds spendable Free Vault Reserve.{hint}")
            if intent["source"] == "manual" and use_protected_cash:
                return quantity, {
                    "nonprotected_budget_quote": nonprotected_budget,
                    "retained_available_quote": retained_reserve,
                    "required_quote": required_quote,
                }, limit_price
        return quantity, None, limit_price

    def _validate_fee_fuel(self, intent: dict[str, Any], symbol_info: dict[str, Any], balances: dict) -> Decimal:
        request = intent["request"]
        if (
            intent["account_key"] != FUEL_ACCOUNT or intent["source"] != "manual" or intent["swing_id"]
            or (intent["symbol"], intent["asset_symbol"], intent["quote_symbol"], intent["side"])
            != ("BNBUSDT", "BNB", "USDT", "buy")
            or request.get("treasury_intake") or request.get("use_protected_cash")
        ):
            raise ValueError("Fee fuel must be a standalone BNB/USDT buy from Spendable Cash.")
        budget = parse_budget(request.get("fee_fuel_budget_quote"))
        if symbol_info.get("quoteOrderQtyMarketAllowed") is not True:
            raise ValueError("Binance does not allow quote-budget market orders for BNB/USDT.")
        for rule in symbol_info.get("filters", []):
            if not isinstance(rule, dict):
                continue
            applies_min = (
                (rule.get("filterType") == "MIN_NOTIONAL" and rule.get("applyToMarket"))
                or (rule.get("filterType") == "NOTIONAL" and rule.get("applyMinToMarket"))
            )
            minimum = as_decimal(rule.get("minNotional"))
            if applies_min and minimum is not None and budget < minimum:
                raise ValueError(f"BNB top-up is below the Binance minimum of {_format_decimal(minimum)} USDT.")

        unresolved = list_spot_order_intents(
            statuses={"processing", "validated", "submitted", "accepted", "uncertain",
                      "fill_confirmed", "accounting_error", "accounting_updated"},
            path=self.db_path,
        )
        if any(is_fee_fuel_order(item) and item["intent_id"] != intent["intent_id"] for item in unresolved):
            raise ValueError("A prior BNB top-up is unresolved. Reconcile it before trying again.")
        from api.services.portfolio_service import load_portfolio_snapshot

        portfolio, _ = load_portfolio_snapshot()
        if portfolio["summary"]["spot_fee_fuel"]["started_at_ms"] is None:
            raise ValueError("BNB fee fuel tracking is not active.")
        if budget > spendable_for_fuel(portfolio, balances.get("USDT", {}).get("free")):
            raise ValueError("BNB top-up exceeds current Spendable Cash. Preview it again.")
        return budget

    def _recover_order(self, intent: dict[str, Any]) -> dict[str, Any]:
        try:
            order = self.client.get_order(
                symbol=intent["symbol"],
                origClientOrderId=intent["client_order_id"],
            )
        except Exception as lookup_error:
            raise SpotOrderUncertainError(
                "Binance order outcome is still uncertain; reconcile client order ID "
                f"{intent['client_order_id']} before any new submission."
            ) from lookup_error
        if not isinstance(order, dict):
            raise SpotOrderUncertainError("Binance did not return a recoverable order response.")
        return order

    def _confirm_fill(self, intent: dict[str, Any], order: dict[str, Any]) -> dict[str, Any]:
        summary = _execution_summary(self.client, intent["symbol"], order)
        validation = intent.get("protected_cash_validation")
        if not isinstance(validation, dict) and isinstance(intent.get("result"), dict):
            validation = intent["result"].get("protected_cash_validation")
        if isinstance(validation, dict):
            summary["protected_cash_validation"] = validation
        if summary["executed_quantity"] <= 0:
            if summary["status"] in {"CANCELED", "REJECTED", "EXPIRED"}:
                terminal_status = "rejected" if summary["status"] == "REJECTED" else "failed"
                update_spot_order_intent(
                    intent["intent_id"],
                    {"status": terminal_status, "error": f"Binance order ended with status {summary['status']}.", "result_json": summary},
                    expected_statuses={"submitted", "accepted", "uncertain"},
                    path=self.db_path,
                )
                raise SpotOrderRejectedError(
                    f"Binance order ended with status {summary['status']} and no confirmed fill."
                )
            raise SpotOrderUncertainError(
                f"Binance order {summary['order_id'] or intent['client_order_id']} has no confirmed fill "
                f"and remains in status {summary['status']}. Reconcile it before retrying."
            )
        if summary["status"] not in {"FILLED", "CANCELED", "REJECTED", "EXPIRED"}:
            update_spot_order_intent(
                intent["intent_id"],
                {
                    "status": "uncertain",
                    "exchange_order_id": summary["order_id"],
                    "executed_quantity": summary["executed_quantity"],
                    "executed_quote_quantity": summary["executed_quote_quantity"],
                    "average_price": summary["average_price"],
                    "fee_amount": summary["fee_amount"],
                    "fee_asset": summary["fee_asset"],
                    "error": "The Binance order has partial fills but is not terminal yet.",
                    "result_json": summary,
                },
                expected_statuses={"submitted", "accepted", "uncertain"},
                path=self.db_path,
            )
            raise SpotOrderUncertainError(
                f"Binance order {summary['order_id'] or intent['client_order_id']} has partial fills and remains "
                f"in status {summary['status']}. Accounting will wait for a terminal exchange status."
            )
        update_spot_order_intent(
            intent["intent_id"],
            {
                "status": "fill_confirmed",
                "exchange_order_id": summary["order_id"],
                "executed_quantity": summary["executed_quantity"],
                "executed_quote_quantity": summary["executed_quote_quantity"],
                "average_price": summary["average_price"],
                "fee_amount": summary["fee_amount"],
                "fee_asset": summary["fee_asset"],
                "result_json": summary,
            },
            expected_statuses={"submitted", "accepted", "uncertain"},
            path=self.db_path,
        )
        return summary

    def _settle_confirmed_fill(self, intent: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
        fee_fuel = is_fee_fuel_order(intent)
        if fee_fuel and not summary.get("commission_details_complete"):
            # Recovery can fetch the original fills, but never places a replacement order.
            try:
                recovered_summary = _execution_summary(self.client, intent["symbol"], self._recover_order(intent))
                if not recovered_summary.get("commission_details_complete"):
                    raise ValueError("Binance did not return all commissions for this BNB top-up.")
                if recovered_summary.get("order_id") != summary.get("order_id"):
                    raise ValueError("Recovered BNB top-up does not match the confirmed order.")
            except Exception as exc:
                self._safe_error_state(
                    intent["intent_id"],
                    {"status": "accounting_error", "error": str(exc)[:350], "result_json": summary},
                    expected_statuses={"fill_confirmed", "accounting_error", "accounting_updated"},
                )
                raise SpotOrderAccountingError("BNB top-up fees are not confirmed; recover settlement only.") from exc
            summary = recovered_summary
        if intent.get("swing_id"):
            swing = load_spot_swing(intent["swing_id"], path=self.db_path)
            if swing is None:
                raise ValueError("The Spot order references a missing Swing.")
            if swing["account_key"] != intent["account_key"]:
                raise ValueError("Spot order and Swing belong to different Treasury accounts.")
            if swing["asset_symbol"] != intent["asset_symbol"] or swing["quote_symbol"] != intent["quote_symbol"]:
                raise ValueError("Spot order and Swing markets do not match.")

        commissions = summary.get("commissions") if isinstance(summary.get("commissions"), dict) else {}
        base_fee = _as_float(commissions.get(intent["asset_symbol"])) or 0.0
        quote_fee = _as_float(commissions.get(intent["quote_symbol"])) or 0.0
        ledger_quantity = float(summary["executed_quantity"])
        ledger_quantity += base_fee * (-1 if intent["side"] == "buy" else 1)
        ledger_price = _as_float(summary.get("average_price"))
        executed_quote = _as_float(summary.get("executed_quote_quantity")) or 0.0
        if intent["side"] == "buy" and ledger_quantity > 0 and executed_quote > 0:
            embedded_quote_fee = quote_fee if summary.get("fee_asset") != intent["quote_symbol"] else 0.0
            ledger_price = (executed_quote + embedded_quote_fee) / ledger_quantity
        transaction_id = f"spot-order:{intent['intent_id']}"
        source_label = "Strategy" if intent["source"] == "strategy" else "Manual"
        request = intent.get("request") if isinstance(intent.get("request"), dict) else {}
        transaction = {
            "transaction_id": transaction_id,
            "account_key": intent["account_key"],
            "executed_at": datetime.fromtimestamp(int(summary["executed_at_ms"]) / 1000, tz=UTC).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "tx_type": intent["side"],
            "asset_symbol": intent["asset_symbol"],
            "quote_symbol": intent["quote_symbol"],
            "quantity": ledger_quantity,
            "price": ledger_price,
            "fee_amount": summary.get("fee_amount"),
            "fee_asset": summary.get("fee_asset"),
            "source": f"binance_{intent['source']}",
            "status": "settled",
            "note": f"{source_label} Binance Spot {intent['side'].upper()} settled by the unified executor.",
            "external_order_id": summary.get("order_id"),
            "custody_location": "binance",
            "source_custody": None,
            "destination_custody": None,
            "spot_order_intent_id": intent["intent_id"],
            "swing_id": intent.get("swing_id"),
            "executed_quote_quantity": executed_quote,
            "commissions": summary.get("commissions") or {},
            "reason_text": intent.get("reason_text"),
            "reason": intent.get("reason") if isinstance(intent.get("reason"), dict) else {},
            "strategy_action_type": request.get("strategy_action_type"),
            "treasury_intake": bool(request.get("treasury_intake")),
            "ledger_projection_deferred": True,
        }
        if fee_fuel:
            transaction.update({
                "tx_type": "withdraw",
                "asset_symbol": "USDT",
                "quantity": executed_quote + quote_fee,
                "price": 1.0,
                "source": FUEL_EXPENSE_SOURCE,
                "capital_effect": "none",
                "fee_fuel_bnb_received": ledger_quantity,
                "note": "Converted Spendable Cash to BNB fee fuel.",
                "ledger_projection_deferred": False,
            })
        protected_use = None
        cash_retention = None
        target_ratchet = None
        accumulation_ratchet = None
        manual_target_ratchet = None
        swing_economics = None
        try:
            if fee_fuel:
                record_top_up(intent, summary, transaction, path=self.db_path)
                persisted_transaction = transaction
            else:
                with runtime_db_transaction(self.db_path, write=True) as db:
                    existing = list_portfolio_transactions(account_key=intent["account_key"], path=db)
                    persisted_transaction = next(
                        (item for item in existing if item.get("transaction_id") == transaction_id),
                        None,
                    )
                    if persisted_transaction is None:
                        persisted_transaction = append_portfolio_transaction(transaction, path=db)
                    ensure_spot_quote_leg(persisted_transaction, path=db)
                    record_order_fees(db, intent, summary)

            validation = summary.get("protected_cash_validation")
            if (
                intent["source"] == "manual"
                and intent["side"] == "buy"
                and bool(request.get("use_protected_cash"))
                and isinstance(validation, dict)
            ):
                nonprotected_budget = _as_float(validation.get("nonprotected_budget_quote")) or 0.0
                protected_required = max(0.0, executed_quote + quote_fee - nonprotected_budget)
                if protected_required > 0:
                    protected_use = consume_portfolio_retained_cash(
                        protected_required,
                        reference_id=f"spot-order:{intent['intent_id']}:protected-cash",
                        use_type=("manual_bargain_close" if intent.get("swing_id") else "manual_buy"),
                        account_key=intent["account_key"],
                        context={
                            "intent_id": intent["intent_id"],
                            "swing_id": intent.get("swing_id"),
                            "executed_quote_quantity": executed_quote,
                            "quote_fee": quote_fee,
                            "nonprotected_budget_quote": nonprotected_budget,
                        },
                        path=self.db_path,
                    )
            if bool(request.get("treasury_intake")):
                initial_target = _as_float(request.get("initial_target_quantity"))
                if initial_target is None or initial_target <= 0:
                    raise ValueError("Treasury intake is missing its requested Target Holding.")
                ensure_portfolio_asset_policies(
                    [
                        {
                            "asset_symbol": intent["asset_symbol"],
                            "quote_symbol": intent["quote_symbol"],
                            "target_quantity": initial_target,
                            "minimum_holding_pct": 100.0,
                            "trading_objective": "accumulate_cash",
                        }
                    ],
                    account_key=intent["account_key"],
                    path=self.db_path,
                )

            if (
                intent["source"] == "manual"
                and not intent.get("swing_id")
                and not bool(request.get("treasury_intake"))
                and not fee_fuel
            ):
                manual_target_ratchet = apply_manual_spot_target_ratchet(
                    intent["intent_id"],
                    transaction_id,
                    path=self.db_path,
                )

            if intent.get("swing_id"):
                fills = summary.get("fills") if isinstance(summary.get("fills"), list) else []
                if not fills:
                    fills = [
                        {
                            "fill_index": 0,
                            "trade_id": None,
                            "quantity": summary["executed_quantity"],
                            "price": summary["average_price"],
                            "quote_quantity": summary.get("executed_quote_quantity"),
                            "fee_amount": summary.get("fee_amount"),
                            "fee_asset": summary.get("fee_asset"),
                            "executed_at_ms": summary.get("executed_at_ms"),
                        }
                    ]
                for fill_index, fill in enumerate(fills):
                    trade_id = str(fill.get("trade_id") or "").strip() or None
                    execution_suffix = f"trade:{trade_id}" if trade_id else f"fill:{fill_index}"
                    append_spot_swing_execution(
                        {
                            "execution_id": f"spot-order:{intent['intent_id']}:{execution_suffix}",
                            "swing_id": intent["swing_id"],
                            "spot_order_intent_id": intent["intent_id"],
                            "venue": intent["venue"],
                            "symbol": intent["symbol"],
                            "side": intent["side"],
                            "quantity": fill["quantity"],
                            "price": fill["price"],
                            "quote_quantity": fill.get("quote_quantity"),
                            "fee_amount": fill.get("fee_amount"),
                            "fee_asset": fill.get("fee_asset"),
                            "exchange_order_id": summary.get("order_id"),
                            "exchange_trade_id": trade_id,
                            "exchange_execution_key": (
                                f"{intent['venue']}:{intent['symbol']}:trade:{trade_id}"
                                if trade_id
                                else f"{intent['venue']}:{intent['symbol']}:order:{summary.get('order_id')}:fill:{fill_index}"
                            ),
                            "source": intent["source"],
                            "reason_text": intent.get("reason_text"),
                            "reason": intent.get("reason") or {},
                            "executed_at_ms": fill.get("executed_at_ms") or summary["executed_at_ms"],
                            "order_summary": summary,
                        },
                        path=self.db_path,
                    )
                cash_retention = apply_spot_swing_cash_retention(
                    intent["swing_id"],
                    path=self.db_path,
                )
                target_ratchet = apply_spot_swing_target_ratchet(
                    intent["swing_id"],
                    path=self.db_path,
                )
                swing_economics = calculate_swing_economics(
                    swing,
                    list_spot_swing_executions(intent["swing_id"], path=self.db_path),
                )
            elif (
                intent["source"] == "strategy"
                and intent["side"] == "buy"
                and str(request.get("strategy_action_type") or "").strip().lower()
                == "accumulate_asset"
            ):
                action_key = str(request.get("strategy_action_key") or "").strip()
                accumulation_ratchet = apply_spot_accumulation_target_ratchet(
                    action_key,
                    intent_id=intent["intent_id"],
                    net_acquired_quantity=ledger_quantity,
                    deployed_quote_quantity=executed_quote + quote_fee,
                    average_price=float(ledger_price or summary["average_price"]),
                    fee_amount=_as_float(summary.get("fee_amount")),
                    fee_asset=str(summary.get("fee_asset") or "").strip().upper() or None,
                    path=self.db_path,
                )
            project_portfolio_transaction(
                persisted_transaction,
                settlement=None if fee_fuel else {
                    "protected_cash_use": protected_use,
                    "cash_retention": cash_retention,
                    "target_ratchet": target_ratchet,
                    "accumulation_ratchet": accumulation_ratchet,
                    "manual_target_ratchet": manual_target_ratchet,
                    "swing_economics": swing_economics,
                },
                path=self.db_path,
            )
        except Exception as accounting_error:  # noqa: BLE001
            self._safe_error_state(
                intent["intent_id"],
                {
                    "status": "accounting_error",
                    "error": f"Binance fill was confirmed, but local accounting failed: {str(accounting_error)[:350]}",
                    "result_json": summary,
                },
                expected_statuses={"fill_confirmed", "accounting_error", "accounting_updated"},
            )
            raise SpotOrderAccountingError(
                f"Binance order {summary.get('order_id')} filled, but Treasury/Swing reconciliation failed. "
                "Do not retry this order; retry settlement only."
            ) from accounting_error

        result = {
            **summary,
            "intent_id": intent["intent_id"],
            "ledger_transaction_id": transaction_id,
            "requested_quantity": intent["requested_quantity"],
            "side": intent["side"],
            "asset_symbol": intent["asset_symbol"],
            "quote_symbol": intent["quote_symbol"],
            "source": intent["source"],
            "swing_id": intent.get("swing_id"),
            "reason_text": intent.get("reason_text"),
            "reason": intent.get("reason") if isinstance(intent.get("reason"), dict) else {},
            "strategy_action_type": request.get("strategy_action_type"),
            "treasury_intake": bool(request.get("treasury_intake")),
            **({"fee_fuel_bnb_received": ledger_quantity} if fee_fuel else {}),
            "protected_cash_used": (
                float(protected_use["consumed_quote"])
                if protected_use is not None
                else 0.0
            ),
        }
        updated = update_spot_order_intent(
            intent["intent_id"],
            {"status": "accounting_updated", "error": None, "result_json": result},
            expected_statuses={"fill_confirmed", "accounting_error", "accounting_updated"},
            path=self.db_path,
        )
        final_status = "filled" if str(summary.get("status") or "").upper() == "FILLED" else "partially_filled"
        update_spot_order_intent(
            intent["intent_id"],
            {"status": final_status, "error": None, "result_json": result},
            expected_statuses={"accounting_updated"} if updated is not None else {final_status},
            path=self.db_path,
        )
        return result

    def execute(self, intent_id: str) -> dict[str, Any]:
        with self._execution_lock:
            return self._execute_locked(intent_id)

    def _execute_locked(self, intent_id: str) -> dict[str, Any]:
        execution_enabled = str(os.getenv("SCROOGE_SPOT_EXECUTION_ENABLED", "0") or "0").strip().lower() not in {
            "", "0", "false", "no", "off",
        }
        if not execution_enabled:
            raise RuntimeError("Real Binance Spot execution is disabled by the deployment safety switch.")
        intent = load_spot_order_intent(intent_id, path=self.db_path)
        if intent is None:
            raise LookupError("Spot order intent was not found.")
        if intent["status"] in {"filled", "partially_filled"}:
            return intent["result"] or intent
        if (intent.get("request") or {}).get("inventory_repair_id"):
            raise ValueError("This legacy inventory repair must be reconciled separately; no new order was submitted.")
        if intent["status"] in {"fill_confirmed", "accounting_error", "accounting_updated"}:
            if not isinstance(intent.get("result"), dict):
                raise SpotOrderAccountingError("Confirmed fill data is missing; manual reconciliation is required.")
            return self._settle_confirmed_fill(intent, intent["result"])

        recover_exchange_order = intent["status"] in {
            "processing",
            "validated",
            "submitted",
            "accepted",
            "uncertain",
        }
        if intent["status"] not in {"queueing", "queued", "processing", "validated", "submitted", "accepted", "uncertain"}:
            raise ValueError(f"Spot order intent cannot execute from status {intent['status']}.")
        order_may_exist = recover_exchange_order
        try:
            if recover_exchange_order:
                order = self._recover_order(intent)
            else:
                claimed = update_spot_order_intent(
                    intent_id,
                    {"status": "processing", "error": None},
                    expected_statuses={"queueing", "queued"},
                    path=self.db_path,
                )
                if claimed is None:
                    raise SpotOrderExecutionInProgressError(
                        "Another worker already claimed this Spot order intent."
                    )
                try:
                    order_amount, protected_cash_validation, limit_price = (
                        self._validate_for_submission(intent)
                    )
                    if protected_cash_validation is not None:
                        intent["protected_cash_validation"] = protected_cash_validation
                except ValueError as exc:
                    raise SpotOrderValidationError(str(exc)) from exc
                update_spot_order_intent(
                    intent_id,
                    {
                        "status": "validated",
                        "error": None,
                        "result_json": (
                            {"protected_cash_validation": protected_cash_validation}
                            if protected_cash_validation is not None
                            else None
                        ),
                    },
                    expected_statuses={"processing", "validated"},
                    path=self.db_path,
                )
                order = self._submit(intent, order_amount, limit_price=limit_price)
                order_may_exist = True
                exchange_order_id = str(order.get("orderId")) if order.get("orderId") is not None else None
                update_spot_order_intent(
                    intent_id,
                    {
                        "status": "submitted",
                        "exchange_order_id": exchange_order_id,
                        "result_json": {
                            "submitted_order": order,
                            **(
                                {"protected_cash_validation": protected_cash_validation}
                                if protected_cash_validation is not None
                                else {}
                            ),
                        },
                    },
                    expected_statuses={"validated"},
                    path=self.db_path,
                )
                update_spot_order_intent(
                    intent_id,
                    {
                        "status": "accepted",
                        "exchange_order_id": exchange_order_id,
                        "result_json": {
                            "submitted_order": order,
                            **(
                                {"protected_cash_validation": protected_cash_validation}
                                if protected_cash_validation is not None
                                else {}
                            ),
                        },
                    },
                    expected_statuses={"submitted"},
                    path=self.db_path,
                )

            summary = self._confirm_fill(intent, order)
            result = self._settle_confirmed_fill(intent, summary)
            try:
                self._refresh_account()
            except Exception as refresh_error:  # noqa: BLE001
                self.logger.warning("spot_order_post_fill_refresh_failed intent_id=%s error=%s", intent_id, refresh_error)
            self.logger.info(
                "spot_order_filled intent_id=%s source=%s swing_id=%s order_id=%s side=%s symbol=%s quantity=%s",
                intent_id,
                intent["source"],
                intent.get("swing_id"),
                summary["order_id"],
                intent["side"],
                intent["symbol"],
                summary["executed_quantity"],
            )
            return result
        except SpotOrderUncertainError as exc:
            self._safe_error_state(
                intent_id,
                {"status": "uncertain", "error": str(exc)[:500]},
                expected_statuses={"processing", "validated", "submitted", "accepted", "uncertain"},
            )
            self.logger.error("spot_order_outcome_uncertain intent_id=%s error=%s", intent_id, exc)
            raise
        except SpotOrderAccountingError as exc:
            self.logger.error("spot_order_accounting_error intent_id=%s error=%s", intent_id, exc)
            raise
        except SpotOrderRejectedError as exc:
            self.logger.warning("spot_order_rejected intent_id=%s error=%s", intent_id, exc)
            raise
        except SpotOrderValidationError as exc:
            self._safe_error_state(
                intent_id,
                {"status": "failed", "error": str(exc)[:500]},
                expected_statuses={"processing", "validated"},
            )
            self.logger.info("spot_order_validation_failed intent_id=%s error=%s", intent_id, exc)
            raise
        except SpotOrderExecutionInProgressError:
            raise
        except Exception as exc:
            if order_may_exist:
                uncertain = SpotOrderUncertainError(
                    "Binance may have accepted the order, but Scrooge could not complete reconciliation. "
                    f"Reconcile client order ID {intent['client_order_id']} before any new submission."
                )
                self._safe_error_state(
                    intent_id,
                    {"status": "uncertain", "error": str(uncertain)[:500]},
                    expected_statuses={"processing", "validated", "submitted", "accepted", "fill_confirmed", "uncertain"},
                )
                self.logger.error("spot_order_outcome_uncertain intent_id=%s error=%s", intent_id, exc)
                raise uncertain from exc
            self._safe_error_state(
                intent_id,
                {"status": "failed", "error": str(exc)[:500]},
                expected_statuses={"processing", "validated"},
            )
            self.logger.warning("spot_order_failed intent_id=%s error=%s", intent_id, exc)
            raise
