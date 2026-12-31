import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

if "redis" not in sys.modules:
    redis_stub = types.ModuleType("redis")
    redis_stub.Redis = object
    redis_stub.RedisError = RuntimeError
    redis_stub.client = types.SimpleNamespace(Pipeline=object)
    sys.modules["redis"] = redis_stub

from services import portfolio_service, spot_order_service
from core.fee_fuel import FUEL_COMMAND, start_tracking
from core.runtime_db import save_exchange_account_snapshot


class SpotOrderServiceTests(unittest.TestCase):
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

    def test_preview_deadline_matches_queue_check(self):
        with patch.object(portfolio_service, "SPOT_ORDER_PREVIEW_TTL_SECONDS", 12.5):
            preview = portfolio_service.create_spot_order_preview(
                {"asset_symbol": "BTC", "side": "buy", "quantity": 0.25}
            )
            self.assertEqual(preview["preview_expires_at_ms"], preview["created_at_ms"] + 12500)
            with patch.object(portfolio_service.time, "time", return_value=preview["preview_expires_at_ms"] / 1000 + 1):
                with self.assertRaisesRegex(ValueError, "expired"):
                    spot_order_service.queue_spot_order_intent(preview["intent_id"], requested_by="tester")

    def test_repeated_confirmation_queues_one_command(self):
        preview = portfolio_service.create_spot_order_preview(
            {"asset_symbol": "BTC", "side": "buy", "quantity": 0.25}
        )
        command = {
            "command_id": preview["intent_id"],
            "status": "pending",
            "queued_at": "2026-09-23T10:00:00+00:00",
            "action": "spot_order",
        }
        with patch.object(spot_order_service, "enqueue_control_command", return_value=command) as enqueue:
            first = spot_order_service.queue_spot_order_intent(preview["intent_id"], requested_by="tester")
            second = spot_order_service.queue_spot_order_intent(preview["intent_id"], requested_by="tester")

        self.assertEqual(enqueue.call_count, 1)
        self.assertEqual(first["command_id"], preview["intent_id"])
        self.assertEqual(first["intent"]["status"], "queued")
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["command_id"], preview["intent_id"])

    def test_execution_safety_switch_blocks_queueing(self):
        preview = portfolio_service.create_spot_order_preview(
            {"asset_symbol": "BTC", "side": "buy", "quantity": 0.25}
        )
        with patch.dict(os.environ, {"SCROOGE_SPOT_EXECUTION_ENABLED": "0"}):
            with self.assertRaisesRegex(ValueError, "safety switch"):
                spot_order_service.queue_spot_order_intent(preview["intent_id"], requested_by="tester")

    def test_fee_fuel_preview_queues_a_dedicated_command_only_once(self):
        start_tracking(self.db_path)
        with patch.object(
            portfolio_service, "_fetch_market_price",
            side_effect=lambda asset, quote: (1.0 if asset == "USDT" else 100.0, None, "2026-09-23 10:00:00"),
        ):
            portfolio_service.create_portfolio_transaction({
                "tx_type": "deposit", "asset_symbol": "USDT", "quantity": 20, "price": 1,
                "custody_location": "binance",
            })
            preview = portfolio_service.create_fee_fuel_preview(15)
        self.assertEqual(preview["preview_expires_at_ms"],
                         portfolio_service.get_spot_order_intent(preview["intent_id"])["preview_expires_at_ms"])
        with patch.object(spot_order_service, "enqueue_control_command", return_value={}) as enqueue:
            spot_order_service.queue_spot_order_intent(preview["intent_id"], requested_by="tester")
            retry = spot_order_service.queue_spot_order_intent(preview["intent_id"], requested_by="tester")
        self.assertEqual(enqueue.call_count, 1)
        self.assertEqual(enqueue.call_args.kwargs["action"], FUEL_COMMAND)
        self.assertTrue(retry["idempotent_replay"])


if __name__ == "__main__":
    unittest.main()
