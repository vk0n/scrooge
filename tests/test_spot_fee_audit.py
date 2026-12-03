import sqlite3
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from bot.spot_fee_audit import audit_buyback_fees
from core.runtime_db import append_spot_swing_execution, bootstrap_runtime_db, create_spot_swing


class SpotFeeAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "runtime.sqlite3"
        bootstrap_runtime_db(self.path)

    def swing(self, name, *, bought=10, fee=0.1, fee_asset="DOT", objective="accumulate_cash", at=3000):
        create_spot_swing({
            "swing_id": name, "asset_symbol": "DOT", "quote_symbol": "USDT",
            "origin_side": "sell", "trading_objective": objective, "opened_at_ms": 1000,
        }, path=self.path)
        for side, qty, stamp in (("sell", 10, 2000), ("buy", bought, at)):
            if qty is None:
                continue
            append_spot_swing_execution({
                "swing_id": name, "execution_id": f"{name}:{side}", "symbol": "DOTUSDT",
                "side": side, "quantity": qty, "price": 1, "executed_at_ms": stamp,
                "fee_asset": fee_asset if side == "buy" else None,
                "fee_amount": fee if side == "buy" else None,
                "reason": {"action_type": "close", "close_reason": "cleanup"} if side == "buy" else {},
                "exchange_order_id": f"{name}:{side}",
            }, path=self.path)

    def audit(self, path=None):
        return audit_buyback_fees(
            path or self.path,
            since=datetime.fromtimestamp(3, UTC),
            until=datetime.fromtimestamp(5, UTC),
            account="manual_spot",
        )

    def test_base_fee_is_distinct_from_partial_buyback(self):
        self.swing("full")
        self.swing("partial", bought=9)
        self.swing("asset", bought=11, objective="accumulate_asset")
        self.swing("bnb", fee_asset="BNB")
        self.swing("quote", fee_asset="USDT")
        self.swing("open", bought=None)
        self.swing("old", at=2500)
        self.swing("later", at=5000)

        report = self.audit()
        rows = {row["swing_id"]: row for row in report["bargains"]}
        self.assertEqual(set(rows), {"full", "partial", "asset"})
        self.assertEqual(rows["full"]["deficit_from_fee"], "0.1")
        self.assertEqual(rows["partial"]["deficit_before_fee"], "1.0")
        self.assertEqual(rows["partial"]["deficit_after_fee"], "1.1")
        self.assertEqual(rows["partial"]["deficit_from_fee"], "0.1")
        self.assertEqual(rows["asset"]["deficit_from_fee"], "0")
        self.assertEqual(rows["full"]["fee_fills"][0]["order_id"], "full:buy")
        self.assertEqual(
            {row["objective"]: row["deficit_from_fee"] for row in report["totals"]},
            {"accumulate_asset": "0", "accumulate_cash": "0.2"},
        )

    def test_missing_database_is_not_created(self):
        missing = self.path.with_name("missing.sqlite3")
        with self.assertRaises(sqlite3.OperationalError):
            self.audit(missing)
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
