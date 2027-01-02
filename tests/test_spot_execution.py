import json
import logging
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from api.services import portfolio_service
from bot import spot_execution
from bot.spot_execution import (
    SpotOrderAccountingError,
    SpotOrderExecutor,
    SpotOrderRejectedError,
    SpotOrderUncertainError,
    SpotOrderValidationError,
)
from core.fee_fuel import start_tracking
from core.runtime_db import (
    apply_spot_swing_cash_retention,
    append_spot_swing_execution,
    create_spot_swing,
    create_spot_order_intent,
    ensure_spot_strategy_action,
    list_portfolio_asset_policies,
    list_portfolio_transactions,
    list_ledger_entries,
    list_spot_accumulation_target_ratchets,
    list_spot_order_status_events,
    list_spot_swings,
    list_spot_swing_executions,
    load_spot_order_intent,
    load_portfolio_cash_policy,
    load_spot_swing,
    reserve_spot_order_intent,
    save_exchange_account_snapshot,
    spot_inventory_recovery,
    update_spot_order_intent,
    update_spot_strategy_action,
    upsert_portfolio_cash_policy,
)
from core.spot_swing import calculate_swing_economics
from ops import spot_reconciliation
from core.runtime_lock import acquire_runtime_lock
from ops.__main__ import main as ops_main
from ops.spot_reconciliation import adopt_duplicate_buy, register_corrective_sell, register_duplicate_buy


class FakeSpotExecutionClient:
    def __init__(
        self,
        *,
        btc_free: float = 1.0,
        usdt_free: float = 100.0,
        order_status: str = "FILLED",
        commission_amount: float = 0.05,
        commission_asset: str = "USDT",
        executed_at_ms: int = 1_790_120_000_000,
        market_price: float = 100.0,
    ):
        self.btc_free = btc_free
        self.usdt_free = usdt_free
        self.order_status = order_status
        self.commission_amount = commission_amount
        self.commission_asset = commission_asset
        self.executed_at_ms = executed_at_ms
        self.market_price = market_price
        self.create_calls = 0

    def get_account(self, **kwargs):
        return {
            "canTrade": True,
            "balances": [
                {"asset": "BTC", "free": str(self.btc_free), "locked": "0"},
                {"asset": "USDT", "free": str(self.usdt_free), "locked": "0"},
            ],
        }

    def get_symbol_ticker(self, **kwargs):
        return {"symbol": kwargs["symbol"], "price": str(self.market_price)}

    def get_symbol_info(self, symbol):
        base_asset = symbol.removesuffix("USDT")
        return {
            "symbol": symbol,
            "status": "TRADING",
            "baseAsset": base_asset,
            "quoteAsset": "USDT",
            "filters": [
                {"filterType": "LOT_SIZE", "minQty": "0.001", "maxQty": "100", "stepSize": "0.001"},
                {
                    "filterType": "PRICE_FILTER",
                    "minPrice": "0.01",
                    "maxPrice": "1000000",
                    "tickSize": "0.01",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
            ],
        }

    def create_order(self, **kwargs):
        self.create_calls += 1
        self.order_params = kwargs
        return {
            "symbol": kwargs["symbol"],
            "orderId": 42,
            "clientOrderId": kwargs["newClientOrderId"],
            "transactTime": self.executed_at_ms,
            "status": self.order_status,
            "executedQty": kwargs["quantity"],
            "cummulativeQuoteQty": str(float(kwargs["quantity"]) * 100),
        }

    def get_order(self, **kwargs):
        return {
            "symbol": kwargs["symbol"],
            "orderId": 42,
            "clientOrderId": self.order_params["newClientOrderId"],
            "updateTime": self.executed_at_ms,
            "status": self.order_status,
            "executedQty": self.order_params["quantity"],
            "cummulativeQuoteQty": str(float(self.order_params["quantity"]) * 100),
        }

    def get_my_trades(self, **kwargs):
        quantity = float(self.order_params["quantity"])
        return [
            {
                "id": 77,
                "orderId": kwargs["orderId"],
                "price": "100",
                "qty": str(quantity),
                "quoteQty": str(quantity * 100),
                "commission": str(self.commission_amount),
                "commissionAsset": self.commission_asset,
                "time": self.executed_at_ms,
            }
        ]


class SpotExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "runtime.sqlite3"
        self.env = patch.dict(
            os.environ,
            {
                "SCROOGE_DB_PATH": str(self.db_path),
                "SCROOGE_SPOT_EXECUTION_ENABLED": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.enterContext(patch.object(portfolio_service, "PRICE_ENDPOINTS", []))
        self.prices = patch.object(
            portfolio_service,
            "_fetch_market_price",
            return_value=(100.0, None, "2026-09-23 10:00:00"),
        )
        self.prices.start()
        self.addCleanup(self.prices.stop)
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "buy",
                "asset_symbol": "BTC",
                "quantity": 1,
                "price": 90,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )

    def _preview_and_queue(self, side: str, quantity: float):
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        if side == "sell":
            portfolio_service.update_portfolio_asset_policy(
                "BTC",
                {"target_quantity": 1, "minimum_holding_pct": 50},
            )
        preview = portfolio_service.create_spot_order_preview(
            {"asset_symbol": "BTC", "side": side, "quantity": quantity}
        )
        reserved, acquired = reserve_spot_order_intent(
            preview["intent_id"],
            command_id=preview["intent_id"],
            path=self.db_path,
        )
        self.assertTrue(acquired)
        self.assertIsNotNone(reserved)
        update_spot_order_intent(
            preview["intent_id"],
            {"status": "queued"},
            expected_statuses={"queueing"},
            path=self.db_path,
        )
        return preview

    def _fee_fuel_cash(self):
        self.enterContext(patch.object(
            portfolio_service, "_fetch_market_price",
            side_effect=lambda asset, quote: (1.0 if asset == "USDT" else 100.0, None, "2026-09-23 10:00:00"),
        ))
        start_tracking(self.db_path)
        portfolio_service.create_portfolio_transaction({
            "tx_type": "deposit", "asset_symbol": "USDT", "quote_symbol": "USDT",
            "quantity": 100, "price": 1, "custody_location": "binance",
        })
        save_exchange_account_snapshot({
            "captured_at_ms": int(time.time() * 1000), "can_trade": True,
            "balances": [
                {"asset_symbol": "USDT", "free": 200, "locked": 0},
                {"asset_symbol": "BNB", "free": 1, "locked": 0},
            ],
        })

    def test_confirmed_fee_fuel_top_up_and_consumption_do_not_double_count(self):
        class FuelClient(FakeSpotExecutionClient):
            def get_symbol_info(self, symbol):
                return {**super().get_symbol_info(symbol), "quoteOrderQtyMarketAllowed": True}

            def create_order(self, **params):
                self.order_params = params
                self.create_calls += 1
                return {
                    "symbol": "BNBUSDT", "orderId": 42, "clientOrderId": params["newClientOrderId"],
                    "transactTime": self.executed_at_ms, "status": "FILLED", "executedQty": "0.1",
                    "cummulativeQuoteQty": "59.5",
                    "fills": [{"tradeId": 77, "qty": "0.1", "price": "595",
                               "commission": "0.001", "commissionAsset": "BNB"}],
                }

        self._fee_fuel_cash()
        before, _ = portfolio_service.load_portfolio_snapshot()
        self.assertEqual(before["summary"]["spot_fee_fuel"]["quantity_bnb"], 0)
        preview = portfolio_service.create_fee_fuel_preview(60)
        intent_id = preview["intent_id"]
        reserve_spot_order_intent(intent_id, command_id=intent_id, path=self.db_path)
        client = FuelClient(usdt_free=200, executed_at_ms=int(time.time() * 1000))
        executor = SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path)
        with patch.object(spot_execution, "project_portfolio_transaction", side_effect=OSError("ledger unavailable")):
            with self.assertRaises(SpotOrderAccountingError):
                executor.execute(intent_id)
        result = executor.execute(intent_id)
        executor.execute(intent_id)
        after, _ = portfolio_service.load_portfolio_snapshot()
        fuel = after["summary"]["spot_fee_fuel"]

        self.assertEqual(client.create_calls, 1)
        self.assertEqual(client.order_params["quoteOrderQty"], "60")
        self.assertNotIn("quantity", client.order_params)
        self.assertAlmostEqual(result["fee_fuel_bnb_received"], 0.099)
        self.assertAlmostEqual(fuel["quantity_bnb"], 0.099)
        self.assertEqual(fuel["book_value_quote"], 59.5)
        self.assertEqual(after["summary"]["vault_reserve_spendable"], 40.5)
        self.assertEqual(after["summary"]["total_gain"], before["summary"]["total_gain"])
        self.assertNotIn("BNB", {row["asset_symbol"] for row in after["holdings"]})
        self.assertNotIn("BNB", {row["asset_symbol"] for row in list_portfolio_asset_policies(path=self.db_path)})

        trade = self._preview_and_queue("buy", 0.10)
        trade_client = FakeSpotExecutionClient(
            usdt_free=140.5, commission_amount=0.0099, commission_asset="BNB",
            executed_at_ms=client.executed_at_ms + 1,
        )
        trade_executor = SpotOrderExecutor(trade_client, logger=logging.getLogger(__name__), db_path=self.db_path)
        trade_executor.execute(trade["intent_id"])
        trade_executor.execute(trade["intent_id"])
        after_trade, _ = portfolio_service.load_portfolio_snapshot()
        fuel = after_trade["summary"]["spot_fee_fuel"]
        self.assertAlmostEqual(fuel["quantity_bnb"], 0.0891)
        self.assertAlmostEqual(fuel["manual_fees_quote"], 5.95)
        self.assertAlmostEqual(after_trade["summary"]["total_gain"], before["summary"]["total_gain"] - 5.95)
        self.assertAlmostEqual(after_trade["summary"]["strategy_vs_hodl"], before["summary"]["strategy_vs_hodl"])
        self.assertEqual(after_trade["summary"]["vault_reserve_spendable"], 30.5)

    def test_fee_fuel_preview_and_execution_require_managed_spendable_cash(self):
        self._fee_fuel_cash()
        with self.assertRaisesRegex(ValueError, "spendable"):
            portfolio_service.create_fee_fuel_preview(120)
        preview = portfolio_service.create_fee_fuel_preview(60)
        intent_id = preview["intent_id"]
        reserve_spot_order_intent(intent_id, command_id=intent_id, path=self.db_path)
        portfolio_service.transfer_portfolio_retained_cash({"direction": "to_retained", "quantity": 50})
        client = FakeSpotExecutionClient(usdt_free=200)
        with patch.object(client, "get_symbol_info", return_value={
            "status": "TRADING", "baseAsset": "BNB", "quoteAsset": "USDT", "quoteOrderQtyMarketAllowed": True,
        }):
            executor = SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path)
            with self.assertRaisesRegex(SpotOrderValidationError, "Spendable Cash"):
                executor.execute(intent_id)
        self.assertEqual(client.create_calls, 0)

    def test_retired_inventory_repair_cannot_run_as_an_ordinary_spot_order(self):
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path)
        for status in ("queued", "uncertain", "fill_confirmed"):
            with self.subTest(status=status):
                intent_id = f"legacy-repair-{status}"
                create_spot_order_intent({
                    "intent_id": intent_id,
                    "symbol": "BTCUSDT",
                    "asset_symbol": "BTC",
                    "quote_symbol": "USDT",
                    "side": "buy",
                    "requested_quantity": 0.1,
                    "estimated_price": 100,
                    "estimated_quote_value": 10,
                    "inventory_repair_id": "retired-btc",
                }, path=self.db_path)
                update_spot_order_intent(intent_id, {"status": status}, path=self.db_path)
                with self.assertRaisesRegex(ValueError, "legacy inventory repair"):
                    executor.execute(intent_id)
                self.assertEqual(load_spot_order_intent(intent_id, path=self.db_path)["status"], status)
        self.assertEqual(client.create_calls, 0)

    def _queue_preview(self, preview: dict):
        reserved, acquired = reserve_spot_order_intent(
            preview["intent_id"],
            command_id=preview["intent_id"],
            path=self.db_path,
        )
        self.assertTrue(acquired)
        self.assertIsNotNone(reserved)
        update_spot_order_intent(
            preview["intent_id"],
            {"status": "queued"},
            expected_statuses={"queueing"},
            path=self.db_path,
        )

    def _accrue_retained_cash(self, *, retention_pct: float = 25) -> None:
        upsert_portfolio_cash_policy(retention_pct, path=self.db_path)
        create_spot_swing(
            {
                "swing_id": "retention-source",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            },
            path=self.db_path,
        )
        for execution_id, side, price, executed_at_ms in (
            ("retention-source-open", "sell", 100, 1_000),
            ("retention-source-close", "buy", 50, 2_000),
        ):
            append_spot_swing_execution(
                {
                    "execution_id": execution_id,
                    "swing_id": "retention-source",
                    "symbol": "BTCUSDT",
                    "side": side,
                    "quantity": 2,
                    "price": price,
                    "executed_at_ms": executed_at_ms,
                    "source": "strategy",
                    "reason": ({"action_type": "close", "close_reason": "profit_target"} if side == "buy" else {}),
                },
                path=self.db_path,
            )
        apply_spot_swing_cash_retention("retention-source", path=self.db_path)

    def _accumulation_preview(
        self,
        *,
        quantity: float = 0.25,
        maximum_opening_price_exclusive: float | None = None,
    ) -> dict:
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 100,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "target_quantity": 1,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        action_key = "accumulate_asset:BTC:campaign-live:level:1"
        ensure_spot_strategy_action(
            {
                "action_key": action_key,
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "campaign_id": "campaign-live",
                "action_type": "accumulate_asset",
                "side": "buy",
                "signal_level": 1,
                "swing_id": None,
                "requested_quantity": quantity,
                "reason": {"action_type": "accumulate_asset"},
            },
            path=self.db_path,
        )
        preview = portfolio_service.create_strategy_spot_order_intent(
            {
                "asset_symbol": "BTC",
                "side": "buy",
                "quantity": quantity,
                "strategy_action_type": "accumulate_asset",
                "strategy_action_key": action_key,
                "maximum_opening_price_exclusive": maximum_opening_price_exclusive,
                "reason": {"action_type": "accumulate_asset", "signal_level": 1},
            }
        )
        update_spot_strategy_action(
            action_key,
            {"intent_id": preview["intent_id"]},
            path=self.db_path,
        )
        self._queue_preview(preview)
        return preview

    def test_accumulation_fill_uses_net_asset_for_target_and_is_restart_safe(self):
        preview = self._accumulation_preview()
        client = FakeSpotExecutionClient(commission_amount=0.01, commission_asset="BTC")
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])
        executor.execute(preview["intent_id"])

        policy = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        transaction = next(
            item for item in list_portfolio_transactions(path=self.db_path)
            if item.get("spot_order_intent_id") == preview["intent_id"]
            and not item.get("spot_quote_leg")
        )
        quote_legs = [
            item for item in list_portfolio_transactions(path=self.db_path)
            if item.get("base_transaction_id") == transaction["transaction_id"]
            and item.get("spot_quote_leg")
        ]
        self.assertAlmostEqual(transaction["quantity"], 0.24)
        self.assertEqual(len(quote_legs), 1)
        self.assertEqual(quote_legs[0]["asset_symbol"], "USDT")
        self.assertEqual(quote_legs[0]["tx_type"], "sell")
        self.assertAlmostEqual(quote_legs[0]["quantity"], 25)
        self.assertEqual(
            quote_legs[0]["note"],
            "I put this cash to work gathering more BTC.",
        )
        self.assertNotIn("spot-order", quote_legs[0]["note"])
        self.assertAlmostEqual(policy["target_quantity"], 1.24)
        self.assertEqual(len(list_spot_accumulation_target_ratchets(path=self.db_path)), 1)
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(list_spot_swings(path=self.db_path), [])
        ledger_entries, _ = list_ledger_entries(scope="treasury", path=self.db_path)
        settlement_entries = [
            item
            for item in ledger_entries
            if item.get("source_ref") == f"portfolio_transaction:spot-order:{preview['intent_id']}"
        ]
        self.assertEqual(len(settlement_entries), 1)
        self.assertIn("The fill used $25", settlement_entries[0]["message"])
        self.assertIn("raised Target by 0.24 BTC to 1.24 BTC", settlement_entries[0]["message"])
        self.assertTrue(settlement_entries[0]["message"].endswith("to 1.24 BTC."))
        self.assertNotIn("Result:", settlement_entries[0]["message"])
        self.assertEqual(settlement_entries[0]["tone"], "positive")

    def test_pause_blocks_queued_accumulation_but_allows_manual_order(self):
        from core.spot_control import change_spot_entries
        preview = self._accumulation_preview()
        change_spot_entries(True, 0, path=self.db_path)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)
        with self.assertRaisesRegex(SpotOrderValidationError, "Treasury is closed"):
            executor.execute(preview["intent_id"])
        self.assertEqual(client.create_calls, 0)
        manual = self._preview_and_queue("buy", 0.25)
        self.assertEqual(executor.execute(manual["intent_id"])["status"], "FILLED")
        self.assertEqual(client.create_calls, 1)

    def test_pause_does_not_block_reconciliation_of_submitted_accumulation(self):
        from core.spot_control import change_spot_entries
        preview = self._accumulation_preview()
        client = FakeSpotExecutionClient(order_status="PARTIALLY_FILLED")
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)
        with self.assertRaises(SpotOrderUncertainError):
            executor.execute(preview["intent_id"])
        change_spot_entries(True, 0, path=self.db_path)
        client.order_status = "FILLED"
        executor.recover_pending()
        self.assertEqual(load_spot_order_intent(preview["intent_id"], path=self.db_path)["status"], "filled")
        self.assertEqual(client.create_calls, 1)

    def test_accumulation_execution_requires_no_separate_feature_gate(self):
        preview = self._accumulation_preview()
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        result = executor.execute(preview["intent_id"])
        executor.execute(preview["intent_id"])

        self.assertEqual(result["status"], "FILLED")
        self.assertEqual(client.create_calls, 1)
        policy = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        quote_legs = [
            item for item in list_portfolio_transactions(path=self.db_path)
            if item.get("base_transaction_id") == f"spot-order:{preview['intent_id']}"
            and item.get("spot_quote_leg")
        ]
        self.assertAlmostEqual(policy["target_quantity"], 1.25)
        self.assertEqual(len(quote_legs), 1)
        self.assertAlmostEqual(quote_legs[0]["quantity"], 25.05)

    def test_accumulation_execution_is_capped_by_actual_binance_usdt(self):
        preview = self._accumulation_preview()
        client = FakeSpotExecutionClient(usdt_free=20)
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        with self.assertRaisesRegex(SpotOrderValidationError, "Binance USDT balance"):
            executor.execute(preview["intent_id"])

        self.assertEqual(client.create_calls, 0)

    def test_higher_accumulation_level_uses_strict_fok_price_guard(self):
        preview = self._accumulation_preview(maximum_opening_price_exclusive=100.001)
        client = FakeSpotExecutionClient(market_price=100)
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])

        self.assertEqual(client.order_params["type"], "LIMIT")
        self.assertEqual(client.order_params["timeInForce"], "FOK")
        self.assertEqual(client.order_params["price"], "100")

    def test_higher_accumulation_level_waits_above_required_tick(self):
        preview = self._accumulation_preview(maximum_opening_price_exclusive=100)
        client = FakeSpotExecutionClient(market_price=100)
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        with self.assertRaisesRegex(
            SpotOrderValidationError,
            "waiting for a price below",
        ):
            executor.execute(preview["intent_id"])

        self.assertEqual(client.create_calls, 0)

    def test_filled_buy_is_recorded_once_in_treasury_ledger(self):
        preview = self._preview_and_queue("buy", 0.25)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        result = executor.execute(preview["intent_id"])

        self.assertEqual(result["status"], "FILLED")
        self.assertEqual(result["executed_quantity"], 0.25)
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(client.order_params["newClientOrderId"], preview["client_order_id"])
        exchange_entries = [
            item
            for item in list_portfolio_transactions(path=self.db_path)
            if item.get("source") == "binance_manual" and not item.get("spot_quote_leg")
        ]
        self.assertEqual(len(exchange_entries), 1)
        self.assertEqual(exchange_entries[0]["tx_type"], "buy")
        self.assertEqual(exchange_entries[0]["external_order_id"], "42")

        recovered = executor.execute(preview["intent_id"])
        self.assertEqual(recovered["order_id"], "42")
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(load_spot_order_intent(preview["intent_id"], path=self.db_path)["status"], "filled")

    def test_concurrent_execution_submits_one_binance_order(self):
        preview = self._preview_and_queue("buy", 0.25)

        class SlowClient(FakeSpotExecutionClient):
            def create_order(self, **kwargs):
                time.sleep(0.05)
                return super().create_order(**kwargs)

        client = SlowClient()
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(executor.execute, [preview["intent_id"], preview["intent_id"]]))

        self.assertEqual(client.create_calls, 1)
        self.assertEqual([result["order_id"] for result in results], ["42", "42"])

    def test_duplicate_buy_and_corrective_sell_reconciliation_preserve_target(self):
        preview = self._preview_and_queue("buy", 0.25)
        executor = SpotOrderExecutor(
            FakeSpotExecutionClient(),
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )
        executor.execute(preview["intent_id"])
        policy_before = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        snapshot_before, _ = portfolio_service.load_portfolio_snapshot()
        holding_before = next(
            item for item in snapshot_before["holdings"]
            if item["asset_symbol"] == "BTC"
        )
        duplicate = {
            "status": "FILLED",
            "order_id": "43",
            "client_order_id": preview["client_order_id"],
            "executed_quantity": 0.25,
            "submitted_quantity": 0.25,
            "executed_quote_quantity": 25.0,
            "average_price": 100.0,
            "fee_amount": 0.001,
            "fee_asset": "BNB",
            "commissions": {"BNB": 0.001},
            "fills": [],
            "executed_at_ms": 1_790_120_001_000,
        }
        update_spot_order_intent(
            preview["intent_id"],
            {
                "status": "accounting_error",
                "error": "duplicate fill",
                "result_json": duplicate,
            },
            expected_statuses={"filled"},
            path=self.db_path,
        )

        acquire_runtime_lock(self.db_path, live=True).close()
        approval = register_duplicate_buy(
            preview["intent_id"], expected_duplicate_order_id="43", path=self.db_path,
        )
        duplicate_report = register_duplicate_buy(
            preview["intent_id"],
            preview_id=approval["preview_id"],
            expected_duplicate_order_id="43",
            path=self.db_path,
            apply=True,
        )
        duplicate_replay = register_duplicate_buy(
            preview["intent_id"],
            expected_duplicate_order_id="43",
            path=self.db_path,
            apply=True,
        )
        correction = {
            "status": "FILLED",
            "order_id": "44",
            "client_order_id": "operator-correction-44",
            "executed_quantity": 0.25,
            "submitted_quantity": 0.25,
            "executed_quote_quantity": 24.0,
            "average_price": 96.0,
            "fee_amount": 0.001,
            "fee_asset": "BNB",
            "commissions": {"BNB": 0.001},
            "fills": [],
            "executed_at_ms": 1_790_120_002_000,
        }
        approval = register_corrective_sell(preview["intent_id"], correction, path=self.db_path)
        correction_report = register_corrective_sell(
            preview["intent_id"],
            correction,
            preview_id=approval["preview_id"],
            path=self.db_path,
            apply=True,
        )
        correction_replay = register_corrective_sell(
            preview["intent_id"],
            correction,
            path=self.db_path,
            apply=True,
        )

        transactions = list_portfolio_transactions(path=self.db_path)
        reconciliations = [item for item in transactions if item.get("reconciliation_role")]
        quote_legs = [
            item for item in transactions
            if str(item.get("base_transaction_id") or "").startswith(
                f"spot-reconciliation:{preview['intent_id']}:"
            )
        ]
        policy_after = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        snapshot_after, _ = portfolio_service.load_portfolio_snapshot()
        holding_after = next(
            item for item in snapshot_after["holdings"]
            if item["asset_symbol"] == "BTC"
        )
        intent = load_spot_order_intent(preview["intent_id"], path=self.db_path)

        self.assertEqual(duplicate_report["transaction_id"], duplicate_replay["transaction_id"])
        self.assertEqual(correction_report["transaction_id"], correction_replay["transaction_id"])
        self.assertAlmostEqual(correction_report["realized_quote_result"], -1.0)
        self.assertEqual(len(reconciliations), 2)
        self.assertEqual(len(quote_legs), 2)
        self.assertAlmostEqual(policy_after["target_quantity"], policy_before["target_quantity"])
        self.assertAlmostEqual(holding_after["initial_quantity"], holding_before["initial_quantity"])
        self.assertAlmostEqual(holding_after["initial_capital"], holding_before["initial_capital"])
        self.assertAlmostEqual(holding_after["manual_realized_gain"], -1.0)
        self.assertEqual(intent["status"], "filled")
        self.assertEqual(intent["result"]["reconciliation"]["duplicate_position_status"], "closed")

    def test_adopt_duplicate_buy_moves_target_once_without_rebooking_the_fill(self):
        portfolio_service.create_portfolio_transaction({
            "tx_type": "deposit", "asset_symbol": "USDT", "quote_symbol": "USDT",
            "quantity": 100, "price": 1, "custody_location": "binance",
        })
        intent_id = "duplicate-intake"
        create_spot_order_intent({
            "intent_id": intent_id, "symbol": "BTCUSDT", "asset_symbol": "BTC", "side": "buy",
            "requested_quantity": 0.25, "estimated_price": 100, "estimated_quote_value": 25,
            "treasury_intake": True,
        }, path=self.db_path)
        duplicate = {
            "status": "FILLED", "order_id": "43", "executed_quantity": 0.25,
            "executed_quote_quantity": 25, "average_price": 100,
            "executed_at_ms": 1_790_120_001_000, "commissions": {"BNB": 0.001},
        }
        update_spot_order_intent(intent_id, {
            "status": "accounting_error", "exchange_order_id": "42", "result_json": duplicate,
        }, path=self.db_path)
        acquire_runtime_lock(self.db_path, live=True).close()
        approval = register_duplicate_buy(intent_id, expected_duplicate_order_id="43", path=self.db_path)
        register_duplicate_buy(intent_id, expected_duplicate_order_id="43", path=self.db_path,
                               apply=True, preview_id=approval["preview_id"])

        before, _ = portfolio_service.load_portfolio_snapshot()
        btc_before = next(row for row in before["holdings"] if row["asset_symbol"] == "BTC")
        self.assertAlmostEqual(btc_before["effective_entry_cost"], 90)
        self.assertAlmostEqual(btc_before["manual_entry_cost"], 92)
        sell = {
            "orderId": 44, "symbol": "BTCUSDT", "side": "SELL", "status": "CANCELED",
            "origQty": "0.25000000", "executedQty": "0.00000000", "time": 1_790_120_002_000,
        }
        kwargs = {"expected_sell_order_id": "44", "path": self.db_path}
        for invalid in ({"status": "NEW"}, {"executedQty": "0.1"}, {"origQty": "0.1"}, {"executedQty": None}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                adopt_duplicate_buy(intent_id, {**sell, **invalid}, **kwargs, apply=True)
        preview = adopt_duplicate_buy(intent_id, sell, **kwargs, apply=False)
        self.assertAlmostEqual(preview["previous_target_quantity"], 1)
        self.assertAlmostEqual(preview["next_target_quantity"], 1.25)
        self.assertEqual(load_spot_order_intent(intent_id, path=self.db_path)["result"]["reconciliation"][
            "duplicate_position_status"
        ], "open")

        approval = adopt_duplicate_buy(intent_id, path=self.db_path, confirm_sell_cancelled_unfilled=True)
        args = [
            "repair", "spot", "--db-path", str(self.db_path), "--apply", approval["preview_id"], "adopt-duplicate-buy",
            "--intent-id", intent_id, "--confirm-sell-cancelled-unfilled",
        ]
        with (
            patch.object(spot_reconciliation, "create_binance_client", side_effect=AssertionError("Binance called")),
            patch("builtins.print") as output,
        ):
            self.assertEqual(ops_main(args), 0)
        report = json.loads(output.call_args.args[0])
        self.assertEqual(report["corrective_sell_confirmation"], "operator")
        self.assertIsNone(report["cancelled_corrective_order_id"])
        replay = adopt_duplicate_buy(intent_id, path=self.db_path, confirm_sell_cancelled_unfilled=True, apply=True)
        self.assertFalse(report["idempotent_replay"])
        self.assertTrue(replay["idempotent_replay"])
        with self.assertRaisesRegex(ValueError, "adopted"):
            register_corrective_sell(intent_id, {}, path=self.db_path, apply=True)
        with self.assertRaisesRegex(ValueError, "already resolved"):
            register_duplicate_buy(intent_id, expected_duplicate_order_id="43", path=self.db_path, apply=True)

        after, _ = portfolio_service.load_portfolio_snapshot()
        btc_after = next(row for row in after["holdings"] if row["asset_symbol"] == "BTC")
        self.assertAlmostEqual(btc_after["target_quantity"], 1.25)
        self.assertAlmostEqual(btc_after["effective_entry_cost"], 92)
        for field in ("quantity", "manual_entry_cost", "manual_realized_gain"):
            self.assertAlmostEqual(btc_after[field], btc_before[field])
        for field in ("vault_reserve", "vault_reserve_committed", "invested_capital", "total_gain"):
            self.assertAlmostEqual(after["summary"][field], before["summary"][field])
        self.assertEqual(after["transaction_count"], before["transaction_count"])

    def test_manual_buy_increases_target_by_net_received_asset_once(self):
        preview = self._preview_and_queue("buy", 0.25)
        executor = SpotOrderExecutor(
            FakeSpotExecutionClient(commission_amount=0.01, commission_asset="BTC"),
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])
        executor.execute(preview["intent_id"])

        policy = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        self.assertAlmostEqual(policy["target_quantity"], 1.24)

    def test_manual_buy_debits_quote_cash_without_adding_owner_capital(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 100,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        preview = self._preview_and_queue("buy", 0.25)
        executor = SpotOrderExecutor(
            FakeSpotExecutionClient(
                commission_amount=0.05,
                commission_asset="USDT",
                executed_at_ms=int(time.time() * 1000) + 1_000,
            ),
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])
        with patch.object(
            portfolio_service,
            "_fetch_market_price",
            side_effect=lambda asset, quote: (
                1.0 if asset == "USDT" else 100.0,
                None,
                "2026-10-07 19:10:00",
            ),
        ):
            snapshot, _ = portfolio_service.load_portfolio_snapshot()
        executor.execute(preview["intent_id"])
        with patch.object(
            portfolio_service,
            "_fetch_market_price",
            side_effect=lambda asset, quote: (
                1.0 if asset == "USDT" else 100.0,
                None,
                "2026-10-07 19:10:00",
            ),
        ):
            repeated_snapshot, _ = portfolio_service.load_portfolio_snapshot()

        quote_legs = [
            item for item in list_portfolio_transactions(path=self.db_path)
            if item.get("base_transaction_id") == f"spot-order:{preview['intent_id']}"
            and item.get("spot_quote_leg")
        ]
        self.assertEqual(len(quote_legs), 1)
        self.assertEqual(quote_legs[0]["tx_type"], "sell")
        self.assertAlmostEqual(quote_legs[0]["quantity"], 25.05)
        self.assertEqual(
            quote_legs[0]["note"],
            "At your request, I put this cash to work gathering more BTC.",
        )
        self.assertNotIn("spot-order", quote_legs[0]["note"])
        self.assertAlmostEqual(snapshot["summary"]["dry_powder"], 74.95)
        self.assertAlmostEqual(snapshot["summary"]["invested_capital"], 190)
        self.assertAlmostEqual(snapshot["summary"]["total_value"], 199.95)
        self.assertAlmostEqual(snapshot["summary"]["total_gain"], 9.95)
        self.assertEqual(repeated_snapshot["summary"], snapshot["summary"])

    def test_manual_sell_beyond_policy_floor_decreases_target_by_total_asset_debit_once(self):
        preview = self._preview_and_queue("sell", 0.75)
        executor = SpotOrderExecutor(
            FakeSpotExecutionClient(commission_amount=0.01, commission_asset="BTC"),
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])
        executor.execute(preview["intent_id"])

        policy = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        self.assertAlmostEqual(policy["target_quantity"], 0.24)

    def test_manual_sell_credits_quote_cash_without_changing_owner_capital(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 100,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        preview = self._preview_and_queue("sell", 0.25)
        executor = SpotOrderExecutor(
            FakeSpotExecutionClient(
                commission_amount=0.05,
                commission_asset="USDT",
                executed_at_ms=int(time.time() * 1000) + 1_000,
            ),
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])
        with patch.object(
            portfolio_service,
            "_fetch_market_price",
            side_effect=lambda asset, quote: (
                1.0 if asset == "USDT" else 100.0,
                None,
                "2026-10-07 19:10:00",
            ),
        ):
            snapshot, _ = portfolio_service.load_portfolio_snapshot()

        quote_leg = next(
            item for item in list_portfolio_transactions(path=self.db_path)
            if item.get("base_transaction_id") == f"spot-order:{preview['intent_id']}"
            and item.get("spot_quote_leg")
        )
        btc = next(item for item in snapshot["holdings"] if item["asset_symbol"] == "BTC")
        self.assertEqual(quote_leg["tx_type"], "buy")
        self.assertAlmostEqual(quote_leg["quantity"], 24.95)
        self.assertAlmostEqual(snapshot["summary"]["dry_powder"], 124.95)
        self.assertAlmostEqual(snapshot["summary"]["invested_capital"], 190)
        self.assertAlmostEqual(snapshot["summary"]["total_value"], 199.95)
        self.assertAlmostEqual(snapshot["summary"]["total_gain"], 9.95)
        self.assertAlmostEqual(btc["initial_quantity"], 0.75)
        self.assertAlmostEqual(btc["initial_capital"], 67.5)

    def test_executor_quantizes_economic_quantity_and_audits_each_stage(self):
        preview = self._preview_and_queue("buy", 0.2504)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        result = executor.execute(preview["intent_id"])

        self.assertEqual(client.order_params["quantity"], "0.25")
        self.assertEqual(result["requested_quantity"], 0.2504)
        self.assertEqual(result["submitted_quantity"], 0.25)
        self.assertEqual(
            [event["status"] for event in list_spot_order_status_events(preview["intent_id"], path=self.db_path)],
            [
                "previewed",
                "queueing",
                "queued",
                "processing",
                "validated",
                "submitted",
                "accepted",
                "fill_confirmed",
                "accounting_updated",
                "filled",
            ],
        )

    def test_pre_submission_binance_filter_rejection_is_deterministic(self):
        preview = self._preview_and_queue("sell", 0.0004)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        with self.assertRaisesRegex(SpotOrderValidationError, "rounds to zero"):
            executor.execute(preview["intent_id"])

        intent = load_spot_order_intent(preview["intent_id"], path=self.db_path)
        self.assertEqual(intent["status"], "failed")
        self.assertEqual(client.create_calls, 0)

    def test_strategy_candidate_preflight_rejects_dust_before_intent_creation(self):
        client = FakeSpotExecutionClient(market_price=100)
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        with self.assertRaisesRegex(SpotOrderValidationError, "minimum \\$5"):
            executor.preflight_strategy_candidate(
                asset_symbol="BTC",
                quote_symbol="USDT",
                side="buy",
                action_type="accumulate_asset",
                requested_quantity=0.04,
                market_price=100,
                trading_objective="accumulate_asset",
            )

        self.assertEqual(client.create_calls, 0)

    def test_treasury_intake_creates_holding_and_locked_policy_only_after_fill(self):
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [{"asset_symbol": "USDT", "free": 100, "locked": 0}],
            }
        )
        preview = portfolio_service.create_spot_order_preview(
            {
                "asset_symbol": "ETH",
                "side": "buy",
                "quantity": 0.2504,
                "treasury_intake": True,
            }
        )
        before, _ = portfolio_service.load_portfolio_snapshot()
        self.assertNotIn("ETH", {holding["asset_symbol"] for holding in before["holdings"]})
        self._queue_preview(preview)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        executor.execute(preview["intent_id"])

        after, _ = portfolio_service.load_portfolio_snapshot()
        holding = next(item for item in after["holdings"] if item["asset_symbol"] == "ETH")
        self.assertEqual(client.order_params["quantity"], "0.25")
        self.assertEqual(holding["quantity"], 0.25)
        self.assertEqual(holding["target_quantity"], 0.2504)
        self.assertEqual(holding["minimum_holding_pct"], 100)
        self.assertEqual(holding["trading_objective"], "accumulate_cash")

    def test_strategy_fill_uses_same_executor_and_updates_linked_swing(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 100,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "swing-btc-buy",
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 0.25,
                "source": "strategy",
            },
            path=self.db_path,
        )
        preview = portfolio_service.create_strategy_spot_order_intent(
            {
                "asset_symbol": "BTC",
                "side": "buy",
                "quantity": 0.25,
                "swing_id": "swing-btc-buy",
                "reason": {"signal": "buy", "level": 1},
            }
        )
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(commission_amount=0.001, commission_asset="BNB")
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        result = executor.execute(preview["intent_id"])

        self.assertEqual(result["source"], "strategy")
        self.assertEqual(result["swing_id"], "swing-btc-buy")
        strategy_transactions = [
            item
            for item in list_portfolio_transactions(path=self.db_path)
            if item.get("source") == "binance_strategy" and not item.get("spot_quote_leg")
        ]
        self.assertEqual(len(strategy_transactions), 1)
        quote_legs = [
            item for item in list_portfolio_transactions(path=self.db_path) if item.get("spot_quote_leg")
        ]
        self.assertEqual(len(quote_legs), 1)
        self.assertEqual(quote_legs[0]["asset_symbol"], "USDT")
        self.assertEqual(quote_legs[0]["tx_type"], "sell")
        self.assertEqual(quote_legs[0]["quantity"], 25)
        executions = list_spot_swing_executions("swing-btc-buy", path=self.db_path)
        self.assertEqual(len(executions), 1)
        self.assertEqual(executions[0]["spot_order_intent_id"], preview["intent_id"])
        self.assertEqual(executions[0]["exchange_trade_id"], "77")
        self.assertEqual(executions[0]["quantity"], 0.25)
        self.assertEqual(executions[0]["fee_amount"], 0.001)
        self.assertEqual(executions[0]["fee_asset"], "BNB")
        self.assertEqual(strategy_transactions[0]["fee_amount"], 0.001)
        self.assertEqual(strategy_transactions[0]["fee_asset"], "BNB")
        self.assertEqual(strategy_transactions[0]["reason"], {"signal": "buy", "level": 1})
        self.assertEqual(result["reason"], {"signal": "buy", "level": 1})

        executor.execute(preview["intent_id"])
        self.assertEqual(len(list_spot_swing_executions("swing-btc-buy", path=self.db_path)), 1)
        self.assertEqual(
            len([item for item in list_portfolio_transactions(path=self.db_path) if item.get("spot_quote_leg")]),
            1,
        )

    def test_higher_strategy_sell_level_uses_strict_fok_price_guard(self):
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 50},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "swing-btc-sell-l2",
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 0.1,
                "source": "strategy",
            },
            path=self.db_path,
        )
        preview = portfolio_service.create_strategy_spot_order_intent(
            {
                "asset_symbol": "BTC",
                "side": "sell",
                "quantity": 0.1,
                "swing_id": "swing-btc-sell-l2",
                "strategy_action_type": "open",
                "minimum_opening_price_exclusive": 99.001,
                "reason": {"action_type": "open", "signal_level": 2},
            }
        )
        self._queue_preview(preview)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        executor.execute(preview["intent_id"])

        self.assertEqual(client.order_params["type"], "LIMIT")
        self.assertEqual(client.order_params["timeInForce"], "FOK")
        self.assertEqual(client.order_params["price"], "99.01")

    def test_higher_strategy_sell_level_waits_below_required_tick(self):
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {"target_quantity": 1, "minimum_holding_pct": 50},
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "swing-btc-sell-wait",
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 0.1,
                "source": "strategy",
            },
            path=self.db_path,
        )
        preview = portfolio_service.create_strategy_spot_order_intent(
            {
                "asset_symbol": "BTC",
                "side": "sell",
                "quantity": 0.1,
                "swing_id": "swing-btc-sell-wait",
                "strategy_action_type": "open",
                "minimum_opening_price_exclusive": 100,
                "reason": {"action_type": "open", "signal_level": 2},
            }
        )
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(market_price=100)
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        with self.assertRaisesRegex(
            SpotOrderValidationError,
            "waiting for a price above",
        ):
            executor.execute(preview["intent_id"])

        self.assertEqual(client.create_calls, 0)

    def test_asset_profit_close_and_cleanup_cannot_use_spendable_cash(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 200,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "target_quantity": 1,
                "minimum_holding_pct": 50,
                "trading_objective": "accumulate_asset",
            },
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 200, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "asset-close-budget",
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_asset",
                "source": "strategy",
            },
            path=self.db_path,
        )
        append_spot_swing_execution(
            {
                "execution_id": "asset-close-budget-open",
                "executed_at_ms": 1_790_000_000_000,
                "swing_id": "asset-close-budget",
                "symbol": "BTCUSDT",
                "side": "sell",
                "quantity": 1,
                "price": 100,
                "source": "strategy",
            },
            path=self.db_path,
        )
        base = {
            "asset_symbol": "BTC",
            "side": "buy",
            "quantity": 1.5,
            "swing_id": "asset-close-budget",
            "strategy_action_type": "close",
        }

        with self.assertRaisesRegex(ValueError, "only \\$100.00 USDT is available"):
            portfolio_service.create_strategy_spot_order_intent(
                {
                    **base,
                    "reason": {"action_type": "close", "close_reason": "profit_target"},
                }
            )

        with self.assertRaisesRegex(ValueError, "only \\$100.00 USDT is available"):
            portfolio_service.create_strategy_spot_order_intent(
                {**base, "reason": {"action_type": "close", "close_reason": "deep_loss_cleanup"}}
            )
        cleanup = portfolio_service.create_strategy_spot_order_intent(
            {
                **base,
                "quantity": 0.9,
                "reason": {"action_type": "close", "close_reason": "deep_loss_cleanup"},
            }
        )
        self.assertEqual(cleanup["available_quote_quantity"], 100)
        self._queue_preview(cleanup)
        client = FakeSpotExecutionClient(usdt_free=200)
        executor = SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path)
        executor.execute(cleanup["intent_id"])
        self.assertEqual(client.order_params["type"], "LIMIT")
        self.assertEqual(client.order_params["timeInForce"], "FOK")
        self.assertLessEqual(float(client.order_params["price"]) * 0.9 * 1.001, 100)

    def test_cash_peak_buyback_is_limited_to_own_proceeds(self):
        from core.runtime_db import save_spot_buyback, spot_inventory_recovery
        portfolio_service.update_portfolio_asset_policy("BTC",dict(target_quantity=1,
            minimum_holding_pct=40,trading_objective="accumulate_cash"))
        save_exchange_account_snapshot(dict(captured_at_ms=int(time.time()*1000), can_trade=True,
            balances=[dict(asset_symbol="BTC",free=1,locked=0),dict(asset_symbol="USDT",free=500,locked=0)]))
        create_spot_swing(dict(swing_id="peak",asset_symbol="BTC",quote_symbol="USDT",
            origin_side="sell",trading_objective="accumulate_cash",source="strategy"))
        append_spot_swing_execution(dict(swing_id="peak",symbol="BTCUSDT",execution_id="sale-peak",
            executed_at_ms=1_790_000_000_000,side="sell",quantity=1,price=90,source="strategy"))
        snapshot = dict(phase="Armed",trigger=100.8,peak=105,pullback=4.5,rv=4,
                        as_of=int(time.time()*1000),goal=None,armed_at=1_790_000_001_000)
        self.assertTrue(save_spot_buyback("peak",snapshot))
        request = dict(asset_symbol="BTC",side="buy",swing_id="peak",strategy_action_type="close",
                       reason=dict(action_type="close",close_reason="peak_buyback",buyback=snapshot))
        with self.assertRaisesRegex(ValueError, "only \\$90.00 USDT"):
            portfolio_service.create_strategy_spot_order_intent(dict(request,quantity=1))
        preview = portfolio_service.create_strategy_spot_order_intent(dict(request,quantity=.89))
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(usdt_free=500)
        SpotOrderExecutor(client, logger=logging.getLogger(__name__),db_path=self.db_path).execute(preview["intent_id"])
        self.assertEqual(client.order_params["timeInForce"],"FOK")
        self.assertLessEqual(float(client.order_params["price"])*.89*1.001,90)
        self.assertAlmostEqual(spot_inventory_recovery("manual_spot")["BTC","USDT"]["gap"],.11)

    def _manual_buyback(self, price=90, objective="accumulate_cash", sid="old-sale", source="strategy"):
        portfolio_service.update_portfolio_asset_policy("BTC", dict(
            target_quantity=1, minimum_holding_pct=40, trading_objective=objective))
        save_exchange_account_snapshot(dict(captured_at_ms=int(time.time()*1000), can_trade=True,
            balances=[dict(asset_symbol="BTC",free=1,locked=0),dict(asset_symbol="USDT",free=500,locked=0)]))
        # Older SELL: no buyback checkpoint or initial_goal.
        create_spot_swing(dict(swing_id=sid,asset_symbol="BTC",quote_symbol="USDT",
            origin_side="sell",trading_objective=objective,source=source))
        append_spot_swing_execution(dict(swing_id=sid,symbol="BTCUSDT",execution_id="sale-"+sid,
            executed_at_ms=1_790_000_000_000,side="sell",quantity=1,price=price,source=source,
            fee_amount=.1,fee_asset="USDT"))
        return portfolio_service.create_bargain_close_preview(sid)

    def test_manual_loss_close_spends_only_net_proceeds_and_records_gap_once(self):
        preview = self._manual_buyback()
        self.assertAlmostEqual(preview["available_quote_quantity"], 89.9)
        self.assertAlmostEqual(preview["request"]["projected_gap"], 1-preview["requested_quantity"])
        self.assertAlmostEqual(preview["request"]["estimated_spendable"], 0)
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(usdt_free=500)
        executor = SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path)
        executor.execute(preview["intent_id"])
        executor.execute(preview["intent_id"])
        self.assertEqual(client.create_calls, 1)
        order = client.order_params
        self.assertEqual((order["type"],order["timeInForce"]), ("LIMIT","FOK"))
        qty = float(order["quantity"])
        self.assertLessEqual(qty * float(order["price"]) * 1.001, 89.9)
        self.assertLess(qty, 1)
        swing = load_spot_swing("old-sale")
        self.assertEqual((swing["status"],swing["close_reason"]), ("closed","manual"))
        self.assertAlmostEqual(spot_inventory_recovery("manual_spot")["BTC","USDT"]["gap"],1-qty)
        self.assertEqual(list_portfolio_asset_policies()[0]["target_quantity"], 1)
        # A profitable cash Bargain can repair the gap but cannot grow inventory beyond it.
        repair = self._manual_buyback(price=130, sid="repair")
        self.assertAlmostEqual(repair["requested_quantity"], 1 + (1-qty))
        self.assertAlmostEqual(repair["request"]["projected_gap"], 0)

    def test_manual_asset_close_uses_surplus_for_inventory(self):
        preview = self._manual_buyback(price=130, objective="accumulate_asset")
        self.assertGreater(preview["requested_quantity"], 1.29)
        self.assertAlmostEqual(preview["request"]["estimated_committed"], 129.9)

    def test_manual_origin_asset_loss_also_enters_recovery(self):
        preview = self._manual_buyback(objective="accumulate_asset", source="manual")
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(usdt_free=500)
        SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path).execute(preview["intent_id"])
        qty = float(client.order_params["quantity"])
        self.assertAlmostEqual(spot_inventory_recovery("manual_spot")["BTC","USDT"]["gap"], 1-qty)
        self.assertEqual(list_portfolio_asset_policies()[0]["target_quantity"], 1)

    def test_expired_manual_fok_leaves_bargain_open(self):
        class NoFill(FakeSpotExecutionClient):
            def create_order(self, **kwargs):
                return dict(super().create_order(**kwargs), status="EXPIRED", executedQty="0", cummulativeQuoteQty="0")

            def get_my_trades(self, **kwargs):
                return []

        preview = self._manual_buyback()
        self._queue_preview(preview)
        client = NoFill(usdt_free=500)
        with self.assertRaises(SpotOrderRejectedError):
            SpotOrderExecutor(client, logger=logging.getLogger(__name__), db_path=self.db_path).execute(preview["intent_id"])
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(load_spot_swing("old-sale")["status"], "open")
        self.assertEqual(len(list_spot_swing_executions("old-sale")), 1)
        self.assertFalse(spot_inventory_recovery("manual_spot"))

    def test_manual_buyback_refuses_stale_price_without_free_cash_fallback(self):
        preview = self._manual_buyback()
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(usdt_free=500, market_price=110)
        with self.assertRaisesRegex(SpotOrderValidationError, "fresh close preview"):
            SpotOrderExecutor(client,logger=logging.getLogger(__name__),db_path=self.db_path).execute(preview["intent_id"])
        self.assertEqual(client.create_calls, 0)
        self.assertEqual(load_spot_swing("old-sale")["status"], "open")

    def test_manual_buyback_rejects_legacy_and_protected_requests_before_submission(self):
        preview = self._manual_buyback()
        client = FakeSpotExecutionClient(usdt_free=500)
        executor = SpotOrderExecutor(client,logger=logging.getLogger(__name__),db_path=self.db_path)
        request = preview["request"]
        for protected in (True,False):
            legacy = dict(request, use_protected_cash=protected, reason={"action_type":"close","close_reason":"manual"})
            with self.assertRaisesRegex(ValueError, "Protected Cash|fresh close preview"):
                executor._validate_for_submission(dict(preview,request=legacy))
        self.assertEqual(client.create_calls, 0)

    def test_manual_bargain_close_uses_executor_and_closes_linked_swing(self):
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "target_quantity": 0.75,
                "minimum_holding_pct": 100,
                "trading_objective": "accumulate_cash",
            },
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "manual-close-btc",
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 0.25,
                "source": "strategy",
            },
            path=self.db_path,
        )
        append_spot_swing_execution(
            {
                "execution_id": "manual-close-btc-open",
                "swing_id": "manual-close-btc",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 0.25,
                "price": 90,
                "source": "strategy",
                "executed_at_ms": 1_790_000_000_000,
            },
            path=self.db_path,
        )
        preview = portfolio_service.create_bargain_close_preview("manual-close-btc")
        self._queue_preview(preview)
        client = FakeSpotExecutionClient(commission_amount=0.05, commission_asset="USDT")
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        result = executor.execute(preview["intent_id"])

        self.assertEqual(result["status"], "FILLED")
        self.assertEqual(result["swing_id"], "manual-close-btc")
        self.assertEqual(client.order_params["side"], "SELL")
        self.assertEqual(len(list_spot_swing_executions("manual-close-btc", path=self.db_path)), 2)
        closed_swing = load_spot_swing("manual-close-btc", path=self.db_path)
        self.assertEqual(closed_swing["status"], "closed")
        self.assertEqual(closed_swing["close_reason"], "manual")
        quote_legs = [
            item for item in list_portfolio_transactions(path=self.db_path)
            if item.get("spot_quote_leg") and item.get("swing_id") == "manual-close-btc"
        ]
        self.assertEqual(len(quote_legs), 1)
        self.assertEqual(quote_legs[0]["source"], "binance_manual")
        self.assertEqual(quote_legs[0]["tx_type"], "buy")
        policy = next(
            item for item in list_portfolio_asset_policies(path=self.db_path)
            if item["asset_symbol"] == "BTC"
        )
        self.assertEqual(policy["target_quantity"], 0.75)

    def test_live_atomic_close_accepts_normalized_quantity_and_folds_dust(self):
        portfolio_service.update_portfolio_asset_policy(
            "BTC",
            {
                "target_quantity": 0.75,
                "minimum_holding_pct": 100,
                "trading_objective": "accumulate_cash",
            },
        )
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        create_spot_swing(
            {
                "swing_id": "partial-close-dust",
                "account_key": "manual_spot",
                "asset_symbol": "BTC",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_cash",
                "planned_quantity": 0.25,
                "source": "strategy",
            },
            path=self.db_path,
        )
        append_spot_swing_execution(
            {
                "execution_id": "partial-close-dust-open",
                "swing_id": "partial-close-dust",
                "symbol": "BTCUSDT",
                "side": "buy",
                "quantity": 0.25,
                "price": 90,
                "source": "strategy",
                "executed_at_ms": 1_790_000_000_000,
            },
            path=self.db_path,
        )
        preview = portfolio_service.create_strategy_spot_order_intent(
            {
                "asset_symbol": "BTC",
                "side": "sell",
                "quantity": 0.249,
                "swing_id": "partial-close-dust",
                "reason": {"action_type": "close", "close_reason": "profit_target"},
            }
        )
        self._queue_preview(preview)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(
            client,
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        result = executor.execute(preview["intent_id"])

        self.assertEqual(result["status"], "FILLED")
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(len(list_spot_swing_executions("partial-close-dust", path=self.db_path)), 2)
        swing = load_spot_swing("partial-close-dust", path=self.db_path)
        economics = calculate_swing_economics(
            swing,
            list_spot_swing_executions("partial-close-dust", path=self.db_path),
        )
        self.assertEqual(swing["status"], "closed")
        self.assertEqual(economics["remaining_quantity"], 0)

    def test_nonterminal_partial_fill_waits_for_reconciliation_without_resubmission(self):
        preview = self._preview_and_queue("buy", 0.25)
        client = FakeSpotExecutionClient(order_status="PARTIALLY_FILLED")
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        with self.assertRaisesRegex(SpotOrderUncertainError, "partial fills"):
            executor.execute(preview["intent_id"])

        intent = load_spot_order_intent(preview["intent_id"], path=self.db_path)
        self.assertEqual(intent["status"], "uncertain")
        self.assertEqual(intent["executed_quantity"], 0.25)
        self.assertEqual(client.create_calls, 1)
        self.assertFalse(
            any(item.get("source") == "binance_manual" for item in list_portfolio_transactions(path=self.db_path))
        )

        client.order_status = "FILLED"
        recovered = executor.execute(preview["intent_id"])

        self.assertEqual(recovered["status"], "FILLED")
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(load_spot_order_intent(preview["intent_id"], path=self.db_path)["status"], "filled")
        self.assertEqual(
            len([
                item for item in list_portfolio_transactions(path=self.db_path)
                if item.get("source") == "binance_manual" and not item.get("spot_quote_leg")
            ]),
            1,
        )

    def test_manual_preview_cannot_impersonate_strategy_source(self):
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )
        preview = portfolio_service.create_spot_order_preview(
            {
                "asset_symbol": "BTC",
                "side": "buy",
                "quantity": 0.25,
                "source": "strategy",
                "swing_id": "forged-swing",
                "reason": {"signal": "forged"},
            }
        )

        self.assertEqual(preview["source"], "manual")
        self.assertIsNone(preview["swing_id"])

    def test_manual_buy_uses_only_authorized_protected_cash_and_debits_it_once(self):
        portfolio_service.create_portfolio_transaction(
            {
                "tx_type": "deposit",
                "asset_symbol": "USDT",
                "quantity": 100,
                "quote_symbol": "USDT",
                "custody_location": "binance",
            }
        )
        self._accrue_retained_cash()
        save_exchange_account_snapshot(
            {
                "captured_at_ms": int(time.time() * 1000),
                "can_trade": True,
                "balances": [
                    {"asset_symbol": "BTC", "free": 1, "locked": 0},
                    {"asset_symbol": "USDT", "free": 100, "locked": 0},
                ],
            }
        )

        with self.assertRaisesRegex(ValueError, "Authorize Protected Cash"):
            portfolio_service.create_spot_order_preview(
                {"asset_symbol": "BTC", "side": "buy", "quantity": 0.9}
            )
        preview = portfolio_service.create_spot_order_preview(
            {
                "asset_symbol": "BTC",
                "side": "buy",
                "quantity": 0.9,
                "use_protected_cash": True,
            }
        )
        self._queue_preview(preview)
        executor = SpotOrderExecutor(
            FakeSpotExecutionClient(commission_amount=0.05, commission_asset="USDT"),
            logger=logging.getLogger("test.spot-execution"),
            db_path=self.db_path,
        )

        result = executor.execute(preview["intent_id"])
        replay = executor.execute(preview["intent_id"])

        self.assertAlmostEqual(result["protected_cash_used"], 15.05)
        self.assertEqual(replay["protected_cash_used"], result["protected_cash_used"])
        self.assertAlmostEqual(
            load_portfolio_cash_policy(path=self.db_path)["retained_quote_balance"],
            9.95,
        )

    def test_sell_is_revalidated_against_changed_exchange_balance(self):
        preview = self._preview_and_queue("sell", 0.25)
        client = FakeSpotExecutionClient(btc_free=0.1)
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        with self.assertRaisesRegex(ValueError, "Binance free balance changed"):
            executor.execute(preview["intent_id"])

        self.assertEqual(client.create_calls, 0)
        self.assertFalse(any(item.get("source") == "binance_manual" for item in list_portfolio_transactions(path=self.db_path)))

    def test_confirmed_fill_with_ledger_failure_is_not_marked_as_failed(self):
        preview = self._preview_and_queue("buy", 0.25)
        client = FakeSpotExecutionClient()
        executor = SpotOrderExecutor(client, logger=logging.getLogger("test.spot-execution"), db_path=self.db_path)

        with patch.object(spot_execution, "append_portfolio_transaction", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(SpotOrderAccountingError, "Do not retry"):
                executor.execute(preview["intent_id"])

        intent = load_spot_order_intent(preview["intent_id"], path=self.db_path)
        self.assertEqual(intent["status"], "accounting_error")
        self.assertEqual(intent["exchange_order_id"], "42")
        self.assertEqual(intent["executed_quantity"], 0.25)
        self.assertIn("accounting failed", intent["error"])
        self.assertEqual(client.create_calls, 1)

        recovered = executor.execute(preview["intent_id"])
        self.assertEqual(recovered["order_id"], "42")
        self.assertEqual(client.create_calls, 1)
        self.assertEqual(load_spot_order_intent(preview["intent_id"], path=self.db_path)["status"], "filled")
        self.assertEqual(
            len([
                item for item in list_portfolio_transactions(path=self.db_path)
                if item.get("source") == "binance_manual" and not item.get("spot_quote_leg")
            ]),
            1,
        )


if __name__ == "__main__":
    unittest.main()
