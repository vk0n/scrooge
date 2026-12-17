import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from core import runtime_db as db
from core.runtime_lock import acquire_runtime_lock
from ops.__main__ import main
from ops.spot_reconciliation import register_corrective_sell


class OpsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "runtime #1.sqlite3"
        self.db_args = ["--db-path", str(self.path)]

    def invoke(self, args, expected=0):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), expected)
        return json.loads(output.getvalue())

    def rejected(self, args, message):
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
            main(args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, err.getvalue())

    def approved_buy(self):
        args = self.duplicate_commands()
        acquire_runtime_lock(self.path, live=True).close()
        preview = self.invoke(["repair", "spot", *args])
        return ["repair", "spot", "--apply", preview["preview_id"], *args]

    def test_missing_database_never_created(self):
        for args in (
            ["check", *self.db_args],
            ["inspect", "treasury", "BTC", *self.db_args],
            ["repair", "spot", *self.db_args, "register-duplicate-buy", "--intent-id", "x", "--duplicate-order-id", "2"],
        ):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertEqual(exc.exception.code, 2)
            self.assertFalse(self.path.exists())

    def test_historical_warnings_are_not_active_issues(self):
        db.append_event_record({"code": "position_sync_cleared", "ts": "2026-12-07T06:14:34Z"}, path=self.path)
        with db.read_runtime_db(self.path) as conn, self.assertRaises(sqlite3.OperationalError):
            conn.execute("DELETE FROM event_history")
        report = self.invoke(["check", *self.db_args])
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["futures_historical_warnings"][0]["events"], 1)

    def duplicate_commands(self):
        db.create_spot_order_intent({
            "intent_id": "test", "symbol": "BTCUSDT", "asset_symbol": "BTC", "side": "buy",
            "requested_quantity": 1, "estimated_price": 25, "estimated_quote_value": 25,
        }, path=self.path)
        db.update_spot_order_intent("test", {
            "status": "accounting_error", "exchange_order_id": "1",
            "result_json": {"status": "FILLED", "order_id": "2", "executed_quantity": 1,
                            "executed_quote_quantity": 25, "average_price": 25, "executed_at_ms": 1790120001000},
        }, path=self.path)
        args = [*self.db_args, "register-duplicate-buy", "--intent-id", "test", "--duplicate-order-id", "2"]
        return args

    def test_preview_and_inspection_do_not_bootstrap_or_repair(self):
        args = self.duplicate_commands()
        with patch.object(db, "_ensure_schema", side_effect=AssertionError("Unexpected schema write")):
            report = self.invoke(["check", *self.db_args], expected=1)
            self.assertEqual(report["issues"], ["spot.intents"])
            details = self.invoke(["inspect", "treasury", "btc", *self.db_args])
            self.assertEqual(details["spot_intents_for_review"][0]["intent_id"], "test")
            preview = self.invoke(["repair", "spot", *args])
            self.assertFalse(preview["apply"])
        self.assertEqual(db.list_portfolio_transactions(path=self.path), [])
        for state in ("open", "closed", "adopted"):
            db.update_spot_order_intent("test", {
                "status": "filled", "result_json": {"reconciliation": {"duplicate_position_status": state}},
            }, path=self.path)
            report = self.invoke(["check", *self.db_args], expected=int(state == "open"))
            self.assertEqual(bool(report["spot_intents_for_review"]), state == "open")

    def test_order_verification_never_falls_back_to_bot_credentials(self):
        self.duplicate_commands()
        args = ["repair", "spot", *self.db_args, "register-corrective-sell", "--intent-id", "test", "--order-id", "3"]
        with (
            patch.dict(os.environ, {"BINANCE_API_KEY": "bot", "BINANCE_API_SECRET": "secret"}, clear=True),
            patch("ops.spot_reconciliation.dotenv_values") as load,
            patch("ops.spot_reconciliation.create_binance_client") as client,
            redirect_stderr(StringIO()) as err,
            self.assertRaises(SystemExit) as exc,
        ):
            main(args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--use-bot-keys", err.getvalue())
        load.assert_not_called()
        client.assert_not_called()

    def test_explicit_keys_only_for_exchange_checks_and_complete_fills(self):
        self.invoke(self.approved_buy())
        prefix = ["repair", "spot", "--use-bot-keys", *self.db_args]
        args = [*prefix, "register-corrective-sell", "--intent-id", "test", "--order-id", "3"]
        with (
            patch.dict(os.environ, {"BINANCE_API_KEY": "bot", "BINANCE_API_SECRET": "secret"}, clear=True),
            patch("ops.spot_reconciliation.create_binance_client") as factory,
        ):
            self.rejected([*prefix, "adopt-duplicate-buy", "--intent-id", "test",
                           "--confirm-sell-cancelled-unfilled"], "needs no Binance keys")
            factory.assert_not_called()
            client = factory.return_value
            client.get_order.return_value = {
                "orderId": 3, "symbol": "BTCUSDT", "side": "SELL", "status": "FILLED",
                "executedQty": "1", "cummulativeQuoteQty": "27", "updateTime": 1790120002000,
            }
            client.get_my_trades.return_value = []
            self.rejected(args, "incomplete Binance trade history")
            factory.assert_called_once_with("bot", "secret", ping=False)
            client.get_my_trades.return_value = [
                {"id": 5, "qty": "1", "price": "27", "commission": "0.01", "commissionAsset": "USDT"}
            ]
            preview = self.invoke(args)
            self.assertAlmostEqual(preview["quote_return"], 26.99)
            self.assertNotIn("secret", json.dumps(preview))

    def test_missing_lock_and_concurrent_bot_or_repair_block_writes(self):
        args = self.duplicate_commands()
        preview = self.invoke(["repair", "spot", *args])
        apply = ["repair", "spot", "--apply", preview["preview_id"], *args]
        self.rejected(apply, "Missing runtime lock")
        with acquire_runtime_lock(self.path, live=True):
            self.rejected(apply, "Runtime busy")
            self.assertEqual(self.invoke(["repair", "spot", *args]), preview)
        with acquire_runtime_lock(self.path):
            self.rejected(apply, "Runtime busy")
            with self.assertRaisesRegex(RuntimeError, "Runtime busy"):
                acquire_runtime_lock(self.path, live=True)
        self.assertFalse((self.path.parent / "ops-backups").exists())
        self.assertEqual(db.list_portfolio_transactions(path=self.path), [])
        self.invoke(apply)

    def test_unconfirmed_and_stale_preview_are_rejected(self):
        args = self.approved_buy()
        self.rejected([*args[:3], *args[4:]], "--apply")
        self.rejected([*args[:3], "wrong", *args[4:]], "stale preview")
        intent = db.load_spot_order_intent("test", path=self.path)
        db.update_spot_order_intent("test", {
            "result_json": {**intent["result"], "executed_quote_quantity": 26, "average_price": 26},
        }, path=self.path)
        self.rejected(args, "stale preview")
        self.assertFalse((self.path.parent / "ops-backups").exists())
        self.assertEqual(db.list_portfolio_transactions(path=self.path), [])

    def test_same_binance_order_cannot_be_rebooked_under_another_transaction(self):
        args = self.approved_buy()
        tx = {"account_key": "manual_spot", "asset_symbol": "BTC", "quote_symbol": "USDT",
              "quantity": 1, "price": 25, "tx_type": "buy", "source": "binance_manual",
              "external_order_id": "2", "status": "settled"}
        db.append_portfolio_transaction({**tx, "transaction_id": "other-pair", "asset_symbol": "ETH"}, path=self.path)
        db.append_portfolio_transaction({**tx, "transaction_id": "other-account", "account_key": "other"}, path=self.path)
        self.invoke(args)
        sell = {"order_id": "3", "status": "FILLED", "executed_at_ms": 1790120002000, "executed_quantity": 1,
                "average_price": 25, "executed_quote_quantity": 25}
        preview = register_corrective_sell("test", sell, path=self.path)
        db.append_portfolio_transaction({**tx, "tx_type": "sell", "external_order_id": "3",
                                         "transaction_id": "spot-order:other"}, path=self.path)
        with self.assertRaisesRegex(ValueError, "already in the ledger"):
            register_corrective_sell("test", sell, path=self.path, apply=True, preview_id=preview["preview_id"])
        self.assertEqual(len(db.list_event_records(path=self.path)), 1)

    def test_buy_already_booked_under_another_id_is_rejected(self):
        args = self.approved_buy()
        db.append_portfolio_transaction({
            "account_key": "manual_spot", "asset_symbol": "BTC", "quote_symbol": "USDT",
            "quantity": 1, "price": 25, "tx_type": "buy", "external_order_id": "2",
            "transaction_id": "spot-order:other",
        }, path=self.path)
        self.rejected(args, "already in the ledger")
        self.assertEqual(len(db.list_portfolio_transactions(path=self.path)), 1)

    def test_backup_and_audit_once_per_repair(self):
        args = self.approved_buy()
        with patch.object(db, "_ensure_schema", side_effect=AssertionError("Unexpected migration")):
            report = self.invoke(args)
            replay = self.invoke(args)
        self.assertTrue(replay["idempotent_replay"])
        backup = Path(report["backup"])
        self.assertEqual(list(backup.parent.glob("*.sqlite3")), [backup])
        with db.read_runtime_db(backup) as before:
            self.assertEqual(before.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(before.execute("SELECT status FROM spot_order_intents").fetchone()[0], "accounting_error")
            self.assertEqual(before.execute("SELECT COUNT(*) FROM portfolio_transactions").fetchone()[0], 0)
        self.assertEqual(len(db.list_portfolio_transactions(path=self.path)), 2)
        events = db.list_event_records(path=self.path)
        self.assertEqual([row["code"] for row in events], ["ops_repair_applied"])
        self.assertEqual(events[0]["context"], report)

    def test_incompatible_schema_blocks_repair_without_migration(self):
        args = self.approved_buy()
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("DELETE FROM schema_migrations")
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            main(args)
        self.assertIn("No migration attempted", err.getvalue())
        self.assertFalse((self.path.parent / "ops-backups").exists())
        with db.read_runtime_db(self.path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0], 0)

    def test_failed_backup_or_audit_never_leaves_partial_settlement(self):
        args = self.approved_buy()
        for target in ("ops.repair._backup", "ops.repair.append_event_record"):
            with self.subTest(target=target), patch(target, side_effect=OSError("disk full")):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
                self.assertEqual(db.list_portfolio_transactions(path=self.path), [])
                self.assertEqual(db.list_event_records(path=self.path), [])
                self.assertEqual(db.list_ledger_entries(path=self.path), ([], None))
                self.assertEqual(db.load_spot_order_intent("test", path=self.path)["status"], "accounting_error")
