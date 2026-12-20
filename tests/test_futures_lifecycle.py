"""Exchange offline: exercise actual state, history, ledger and SQLite transactions."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bot import control_channel, futures, trade
from api.services.state_service import resolve_open_trade_info, resolve_futures_guard
from bot.state import load_state, save_state
from core import runtime_db as db
from core.engine import resolve_entry_decision
from core.time_utils import utc_now_iso
from ops.diagnostics import inspect_futures

SYMBOL = "BTCUSDT"
OPEN = dict(symbol=SYMBOL, positionSide="BOTH", orderId=13, id=101, qty="0.013", side="SELL",
            commissionAsset="USDT", commission="0.23", realizedPnl="0", price="44917.2", time=1796554803000)
CLOSE = dict(OPEN, orderId=14, id=102, side="BUY", realizedPnl="-42.3033", price="48171.3",
             time=1796624074000, commission="0.31")
SHORT = dict(symbol=SYMBOL, positionSide="BOTH", positionAmt="-0.013", entryPrice="44917.2")


def order(row, ref):
    return dict(symbol=SYMBOL, positionSide="BOTH", status="FILLED", orderId=row["orderId"],
                executedQty=row["qty"], side=row["side"], clientOrderId=ref)


class FuturesLifecycle(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, SCROOGE_DB_PATH=directory + "/test.sqlite",
                                     SCROOGE_FUTURES_EMERGENCY_STOP="0"))
        db.bootstrap_runtime_db()
        self.enterContext(patch.object(futures.event_log, "dispatch_event_push", None))
        self.enterContext(patch.object(futures.event_log, "emit_event"))
        self.client = self.enterContext(patch.object(trade, "_client", Mock()))
        self.addCleanup(trade.clear_runtime_account_cache)
        self.client.futures_get_position_mode.return_value = {"dualSidePosition": False}
        self.client.futures_position_information.return_value = []
        self.client.futures_get_open_orders.return_value = []
        self.client.futures_get_open_algo_orders.return_value = []
        self.client.futures_change_leverage.return_value = {"leverage": 13}
        self.client.futures_exchange_info.return_value = {"symbols": [
            {"symbol": SYMBOL, "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.001"}]}
        ]}
        self.client.futures_create_order.return_value = {"orderId": 13}
        self.state = dict(balance=100, trading_enabled=True, position=None)

    def sync(self):
        futures.reconcile(self.state, SYMBOL, 13)

    def submit(self):
        return futures.submit_entry(self.state, SYMBOL, dict(side="short", size=.0139, entry=44917.2,
                                    sl=47000, tp=43000), 13, {"code": "trade_opened"})

    def confirm(self, row=OPEN):
        ref = self.state["position"]["open_client_id"]
        self.client.futures_get_order.return_value = order(row, ref)
        self.client.futures_position_information.return_value = [SHORT]
        self.client.futures_account_trades.return_value = [row]
        self.sync()
        self.assertFalse(self.state["position"].get("open_pending"), self.state.get("futures_issue"))

    def open(self):
        self.assertTrue(self.submit())
        self.confirm()

    def test_lost_response_flat_then_restart_does_not_repeat_entry(self):
        def lost(**request):
            persisted = load_state()["position"]
            self.assertEqual(request["newClientOrderId"], persisted["open_client_id"])
            self.assertEqual(request["quantity"], "0.013")
            raise TimeoutError()

        self.client.futures_create_order.side_effect = lost
        self.assertFalse(self.submit())
        self.state = load_state()
        ref = self.state["position"]["open_client_id"]
        self.client.futures_get_order.return_value = dict(order(OPEN, ref), status="NEW")
        self.sync()
        self.assertIn("Pending open", inspect_futures(None)["issues"])
        self.assertFalse(self.submit())
        self.confirm()
        self.client.futures_get_order.assert_called_with(symbol=SYMBOL, origClientOrderId=ref)
        self.client.futures_create_order.assert_called_once()

    def test_liquidation_after_unmatched_flat_is_not_lost(self):
        self.open()
        self.client.futures_position_information.return_value = []
        self.sync()
        self.assertTrue(self.state["futures_issue"])
        self.assertEqual(load_state()["position"]["size"], .013)
        self.assertFalse(self.submit())
        self.client.futures_account_trades.return_value = [CLOSE, OPEN, CLOSE]
        self.client.futures_get_order.return_value = order(CLOSE, "autoclose-42")
        self.sync()
        self.sync()
        self.assertIsNone(self.state["position"])
        self.assertFalse(load_state()["trading_enabled"])
        self.assertFalse(self.submit())
        history, = db.list_trade_history_rows()
        self.assertEqual(history["exit_reason"], "liquidation")
        self.assertAlmostEqual(history["net_pnl"], -42.8433)
        self.assertEqual(db.ui_log_row_count(), 2)
        self.assertEqual(db.event_history_row_count(), 2)
        self.client.futures_create_order.assert_called_once()

    def test_office_does_not_mix_pending_or_stale_position_with_latest_snapshot(self):
        self.submit()
        self.state["exchange_position"] = {"position_amt": -.013, "entry_price": 44917.2}
        self.assertEqual(resolve_futures_guard(self.state)["pending"], "Entry")
        self.assertIsNone(resolve_open_trade_info(self.state["position"], state=self.state))
        self.confirm()
        self.assertIsNotNone(resolve_open_trade_info(self.state["position"], state=self.state))
        self.client.futures_position_information.return_value = []
        self.sync()
        restored = load_state()
        self.assertIsNone(resolve_open_trade_info(restored["position"], state=restored))
        self.assertTrue(resolve_futures_guard(restored)["issue"])

    def test_exit_timeout_recovered_by_client_id_without_resubmission(self):
        self.open()
        self.client.futures_create_order.side_effect = TimeoutError()
        self.assertFalse(futures.submit_exit(self.state, SYMBOL))
        self.state = load_state()
        ref = self.state["position"]["close_client_id"]
        self.assertFalse(futures.submit_exit(self.state, SYMBOL))
        self.client.futures_get_order.return_value = order(CLOSE, ref)
        self.client.futures_account_trades.return_value = [OPEN, CLOSE]
        self.client.futures_position_information.return_value = []
        self.sync()
        self.client.futures_get_order.assert_called_with(symbol=SYMBOL, origClientOrderId=ref)
        self.assertEqual(self.client.futures_create_order.call_count, 2)
        history, = db.list_trade_history_rows()
        self.assertEqual(history["exit_client_id"], ref)

    def test_replayed_start_does_not_release_a_later_review(self):
        client = Mock()
        message = json.dumps(dict(id="start-once", created_at=utc_now_iso(), action="start", payload={}))
        client.lpop.side_effect = [message, None, message, None]
        with patch.object(control_channel, "emit_event"):
            self.state.update(trading_enabled=False, futures_review="Previous review")
            control_channel.process_pending_commands(client, self.state, save_state, symbol=SYMBOL)
            self.assertTrue(self.state["trading_enabled"])
            self.state.update(trading_enabled=False, futures_review="New review")
            save_state(self.state, strict=True)
            restored = load_state()
            control_channel.process_pending_commands(client, restored, save_state, symbol=SYMBOL)
            self.assertFalse(restored["trading_enabled"])
            self.assertEqual(restored["futures_review"], "New review")

    def test_reduce_only_manual_close_atomic_retry(self):
        self.open()
        self.client.futures_create_order.return_value = {"orderId": 14}
        self.assertTrue(futures.submit_exit(self.state, SYMBOL))
        request = self.client.futures_create_order.call_args.kwargs
        self.assertEqual((request["side"], request["quantity"], request["reduceOnly"]), ("BUY", "0.013", "true"))
        self.assertFalse(futures.submit_exit(self.state, SYMBOL))
        self.client.futures_get_order.return_value = order(CLOSE, request["newClientOrderId"])
        self.client.futures_account_trades.return_value = [OPEN, CLOSE]
        self.client.futures_position_information.return_value = []
        with patch.object(db, "append_ui_log_entry", side_effect=OSError("disk full")):
            self.sync()
        self.assertEqual(db.trade_history_row_count(), 0)
        self.assertEqual(db.event_history_row_count(), 1)
        self.state = load_state()
        self.assertTrue(self.state["position"]["close_pending"])
        self.sync()
        self.sync()
        self.assertEqual(self.client.futures_create_order.call_count, 2)
        self.assertEqual(db.list_trade_history_rows()[0]["exit_reason"], "manual_close")
        self.assertTrue(self.state["trading_enabled"])
        self.assertEqual(db.trade_history_row_count(), 1)

    def test_partial_external_reduction_and_final_exit(self):
        self.open()
        first = dict(CLOSE, qty=".006", realizedPnl="-19")
        second = dict(CLOSE, orderId=15, id=103, qty=".007", realizedPnl="-23")
        self.client.futures_account_trades.return_value = [OPEN, first]
        self.client.futures_position_information.return_value = [dict(SHORT, positionAmt="-.007")]
        self.sync()
        self.assertEqual(load_state()["position"]["size"], .007)
        self.assertEqual(db.trade_history_row_count(), 0)
        self.client.futures_position_information.return_value = []
        self.client.futures_account_trades.return_value = [OPEN, first, second]
        self.client.futures_get_order.side_effect = [order(first, "mobile"), order(second, "adl_autoclose")]
        self.sync()
        history, = db.list_trade_history_rows()
        self.assertEqual(history["exit_reason"], "adl")
        self.assertEqual(history["size"], .013)
        self.assertEqual(history["exit_fill_ids"], [102, 103])

    def test_unmanaged_requires_explicit_review_even_when_flat_again(self):
        self.client.futures_position_information.return_value = [SHORT]
        self.sync()
        self.client.futures_position_information.return_value = []
        self.sync()
        self.assertTrue(load_state()["futures_review"])
        self.assertFalse(self.submit())
        self.client.futures_create_order.assert_not_called()

    def test_hedge_and_wrong_leverage_block_order(self):
        self.client.futures_get_position_mode.return_value = {"dualSidePosition": True}
        self.assertFalse(self.submit())
        self.sync()
        self.client.futures_get_position_mode.return_value = {"dualSidePosition": False}
        self.client.futures_change_leverage.return_value = {"leverage": 10}
        self.assertFalse(self.submit())
        self.client.futures_create_order.assert_not_called()

    def test_no_order_if_intent_cannot_be_saved(self):
        with patch.object(futures, "save_state", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.submit()
        self.client.futures_create_order.assert_not_called()

    def test_changed_side_blocks_close_and_unconverted_fee_does_not_block_management(self):
        self.assertTrue(self.submit())
        self.confirm(dict(OPEN, commissionAsset="BNB"))
        self.client.futures_position_information.return_value = [dict(SHORT, positionAmt=".013")]
        self.assertFalse(futures.submit_exit(self.state, SYMBOL))
        self.client.futures_create_order.assert_called_once()
        self.client.futures_position_information.return_value = [SHORT]
        self.assertTrue(futures.submit_exit(self.state, SYMBOL))

    def test_external_liquidation_beats_expired_local_exit(self):
        self.open()
        self.client.futures_create_order.return_value = {"orderId": 15}
        self.assertTrue(futures.submit_exit(self.state, SYMBOL, reason="stop_loss"))
        ref = self.state["position"]["close_client_id"]
        self.client.futures_get_order.side_effect = [
            dict(order(CLOSE, ref), orderId=15, status="EXPIRED", executedQty="0"),
            order(CLOSE, "autoclose-42"),
        ]
        self.client.futures_position_information.return_value = []
        self.client.futures_account_trades.return_value = [OPEN, CLOSE]
        self.sync()
        trade_row, = db.list_trade_history_rows()
        self.assertEqual(trade_row["exit_reason"], "liquidation")
        self.assertFalse(self.state["trading_enabled"])

    def test_next_position_in_same_second_is_not_adopted(self):
        self.open()
        self.client.futures_account_trades.return_value = [
            OPEN, CLOSE, dict(OPEN, orderId=15, id=103, time=CLOSE["time"], qty=".007"),
        ]
        self.client.futures_get_order.return_value = order(CLOSE, "autoclose-42")
        self.client.futures_position_information.return_value = [dict(SHORT, positionAmt="-.007", entryPrice="48170.9")]
        self.sync()
        trade_row, = db.list_trade_history_rows()
        self.assertEqual(trade_row["exit_fill_ids"], [102])
        self.assertIsNone(self.state["position"])
        self.assertEqual(self.state["exchange_position"]["position_amt"], -.007)
        self.assertFalse(self.state["trading_enabled"])

    def test_stop_recovered_by_client_id_then_canceled_only_after_verified_close(self):
        os.environ["SCROOGE_FUTURES_EMERGENCY_STOP"] = "1"
        self.client.futures_exchange_info.return_value["symbols"][0]["filters"].append(
            {"filterType": "PRICE_FILTER", "tickSize": ".1"})
        self.assertTrue(self.submit())
        p = self.state["position"]
        ref = "sg" + p["position_id"]
        stop = dict(clientAlgoId=ref, symbol=SYMBOL, side="BUY", positionSide="BOTH", reduceOnly=True,
                    triggerPrice="47000", orderType="STOP_MARKET", workingType="MARK_PRICE",
                    algoStatus="NEW", quantity=".013")
        self.client.futures_get_order.return_value = order(OPEN, p["open_client_id"])
        self.client.futures_position_information.return_value = [
            dict(SHORT, markPrice="44999", liquidationPrice="48000")]
        self.client.futures_account_trades.return_value = [OPEN]
        self.client.futures_create_algo_order.side_effect = TimeoutError()
        self.sync()
        self.state = load_state()
        self.assertEqual(self.state["position"]["stop_client_id"], ref)
        self.client.futures_get_algo_order.return_value = stop
        self.sync()
        self.assertIsNone(self.state.get("futures_issue"))
        self.client.futures_create_algo_order.assert_called_once()
        self.client.futures_cancel_algo_order.assert_not_called()
        self.client.futures_position_information.return_value = []
        self.client.futures_account_trades.return_value = [OPEN, CLOSE]
        self.client.futures_get_order.return_value = order(CLOSE, "mobile")
        self.sync()
        self.client.futures_cancel_algo_order.assert_called_once_with(clientAlgoId=ref)
        self.assertIsNotNone(self.state["position"])
        self.client.futures_get_algo_order.return_value = dict(stop, algoStatus="CANCELED")
        self.sync()
        self.assertIsNone(self.state["position"])
        self.assertEqual(db.trade_history_row_count(), 1)

    def test_unrelated_order_blocks_entry_without_cancellation(self):
        self.client.futures_get_open_orders.return_value = [{"orderId": 42}]
        self.assertFalse(self.submit())
        self.client.futures_create_order.assert_not_called()
        self.client.futures_cancel_order.assert_not_called()

    def test_old_office_command_cannot_close_new_trade(self):
        self.open()
        client = Mock()
        messages = [json.dumps(dict(action="close_position", id=key, created_at=created,
                                    payload={"position_id": pid}))
                    for key, created, pid in [
                        ("stale", "2000-01-01T00:00:00+00:00", self.state["position"]["position_id"]),
                        ("wrong", utc_now_iso(), "different-position"),
                    ]]
        client.lpop.side_effect = [*messages, None]
        with patch.object(control_channel, "emit_event") as emit:
            control_channel.process_pending_commands(client, self.state, Mock(), symbol=SYMBOL)
        self.assertEqual(emit.call_count, 2)
        self.client.futures_create_order.assert_called_once()

    def test_manual_sell_beats_automatic_long(self):
        snapshot = SimpleNamespace(price=100, lower=101, upper=110, rsi=10, ema=90, atr=1)
        config = SimpleNamespace(rsi_long_open_threshold=40, rsi_short_qty_threshold=50,
                                 sl_mult=1, tp_mult=1, leverage=13)
        decision = resolve_entry_decision(snapshot, config=config, qty_local=1, manual_side="sell")
        self.assertEqual(decision.side, "short")
