from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.fee_fuel import project_fuel, record_order_fees, record_top_up, start_tracking
from core.runtime_db import create_spot_order_intent, list_portfolio_transactions, runtime_db_transaction


class FeeFuelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "runtime.sqlite3"
        start_tracking(self.path, started_at_ms=1000)

    def intent(self, ref: str, source: str, asset: str):
        return create_spot_order_intent({
            "intent_id": ref, "source": source, "symbol": f"{asset}USDT",
            "asset_symbol": asset, "quote_symbol": "USDT", "side": "buy",
            "estimated_price": 100, "estimated_quote_value": 10, "requested_quantity": 0.1,
        }, path=self.path)

    def read(self):
        with runtime_db_transaction(self.path) as db:
            return project_fuel(db)

    def record_fee(self, ref: str, timestamp: int, amount: str, *, source: str = "strategy"):
        order = self.intent(ref, source, "BTC")
        summary = {"fills": [{
            "trade_id": str(timestamp), "fee_asset": "BNB",
            "fee_amount": amount, "executed_at_ms": timestamp,
        }]}
        with runtime_db_transaction(self.path, write=True) as db:
            record_order_fees(db, order, summary)
        return order, summary

    def record_purchase(self, ref: str, timestamp: int, amount: float, cost: float):
        order = self.intent(ref, "manual", "BNB")
        summary = {"order_id": ref, "exchange_executed_at_ms": timestamp}
        transaction = {
            "transaction_id": f"spot-order:{ref}", "tx_type": "withdraw", "asset_symbol": "USDT",
            "quantity": cost, "capital_effect": "none", "fee_fuel_bnb_received": amount,
        }
        record_top_up(order, summary, transaction, path=self.path)
        record_top_up(order, summary, transaction, path=self.path)

    def test_cutoff_stays_fixed_and_does_not_price_prior_fees(self):
        start_tracking(self.path, started_at_ms=1300)
        self.record_fee("old", 999, "0.2")
        self.record_fee("post-deploy", 1100, "0.03")
        self.record_purchase("funded", 1200, 0.1, 60)
        result = self.read()
        self.assertEqual(result["started_at_ms"], 1000)
        self.assertEqual(result["quantity_bnb"], 0.1)
        self.assertEqual(result["book_value_quote"], 60)
        self.assertEqual(result["untracked_fees_bnb"], 0.03)
        self.assertEqual(result["strategy_fees_quote"], 0)
        self.assertEqual(len(list_portfolio_transactions(path=self.path)), 1)

    def test_weighted_cost_is_ordered_by_fill_time_and_fees_are_idempotent(self):
        order, summary = self.record_fee("late-strategy", 1600, "0.30")
        self.record_purchase("first", 1100, 0.1, 50)
        self.record_purchase("second", 1300, 0.1, 70)
        self.record_fee("manual", 1400, "0.05", source="manual")
        with runtime_db_transaction(self.path, write=True) as db:
            record_order_fees(db, order, summary)
        result = self.read()
        self.assertEqual(result["quantity_bnb"], 0)
        self.assertEqual(result["book_value_quote"], 0)
        self.assertEqual(result["strategy_fees_quote"], 90)
        self.assertEqual(result["manual_fees_quote"], 30)
        self.assertEqual(result["untracked_fees_bnb"], 0.15)
