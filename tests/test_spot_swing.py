import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from core.runtime_db import (
    apply_spot_swing_target_ratchet,
    spot_inventory_recovery,
    apply_spot_swing_cash_retention,
    append_spot_swing_execution,
    bootstrap_runtime_db,
    create_spot_order_intent,
    create_spot_swing,
    credit_portfolio_retained_cash,
    consume_portfolio_retained_cash,
    list_portfolio_asset_policies,
    list_portfolio_transactions,
    list_spot_swing_executions,
    list_spot_swing_executions_bulk,
    list_spot_swings,
    load_portfolio_cash_policy,
    load_spot_order_intent,
    load_spot_swing,
    ensure_spot_capacity_cleanup_mark,
    upsert_portfolio_asset_policy,
    upsert_portfolio_cash_policy,
)
from core.spot_swing import (
    calculate_swing_economics,
    calculate_target_ratchet,
    mark_swing_economics,
)


class SpotSwingDomainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "runtime.sqlite3"
        self.env = patch.dict(os.environ, {"SCROOGE_DB_PATH": str(self.db_path)})
        self.env.start()
        self.addCleanup(self.env.stop)
        bootstrap_runtime_db(self.db_path)

    def test_new_cash_policy_uses_live_retention_default(self):
        policy = load_portfolio_cash_policy(path=self.db_path)

        self.assertEqual(policy["free_cash_retention_pct"], 40)

    def test_repair_before_growth_across_objectives_and_replays(self):
        upsert_portfolio_asset_policy(dict(asset_symbol="NEAR",quote_symbol="USDT",
            target_quantity=100,minimum_holding_pct=40,trading_objective="accumulate_asset"))
        for sid, qty, objective in [("loss",8,"cash"),("repair",11,"cash"),("gain",13,"asset")]:
            self.create_swing(sid, objective="accumulate_"+objective)
            self.add_execution(sid,sid+"sell","sell",10,10,executed_at_ms=1000)
            self.add_execution(sid,sid+"buy","buy",qty,100/qty,executed_at_ms=2000,
                               reason={"action_type":"close"})
            for _ in range(2):
                apply_spot_swing_target_ratchet(sid)
        self.assertEqual(spot_inventory_recovery("manual_spot")["NEAR","USDT"]["trades"],2)
        self.assertEqual(list_portfolio_asset_policies()[0]["target_quantity"],102)

    def test_armed_peak_survives_new_executor_and_stale_minute(self):
        from bot.spot_strategy import ProgressiveSpotSwingExecutor
        from core.spot_buyback import DAY, market_reading
        from core.spot_strategy import plan_spot_strategy_action
        self.create_swing("test")
        self.add_execution("test","sale","sell",10,100,executed_at_ms=60000)
        now = 84*DAY+60000
        for i,price in enumerate([104,112,111,107]):
            client = Mock()
            executor = ProgressiveSpotSwingExecutor(client,logger=Mock(),db_path=self.db_path)
            at = now + [0,1,1,2][i]*60000
            client.client.get_klines.return_value = [[0,0,0,0,price,0,at-1]]
            market = market_reading(dict(adx=0,efficiency=0,rv20=4),dict(ema=0),at//DAY)
            signal = dict(asset_symbol="NEAR",quote_symbol="USDT",current_at_ms=at,
                          current_price=price,market_symbol="NEARUSDT",daily_market=market)
            items = executor._swing_states("NEAR","USDT")
            executor._observe_buybacks(signal, items, {}, price)
            b = load_spot_swing("test")["reference_state"]["buyback"]
            self.assertEqual(b["phase"],"Armed")
            self.assertEqual(b["peak"],104 if i==0 else 112)
            self.assertEqual(b["armed_at"],now)
            action = plan_spot_strategy_action(signal,{}, {},items,available_quote=10000)
            if i<3:
                self.assertIsNone(action)
            else:
                self.assertEqual(action["reason"]["close_reason"],"peak_buyback")
                self.assertLessEqual(action["requested_quantity"]*price,1000)

    def test_outage_recovers_arm_and_peak_across_midnight_without_stale_orders(self):
        from bot.spot_strategy import ProgressiveSpotSwingExecutor
        from core.spot_buyback import DAY, market_reading
        from core.spot_strategy import plan_spot_strategy_action

        self.create_swing("gap")
        self.add_execution("gap", "sell", "sell", 10, 100, executed_at_ms=60000)
        client = Mock()
        minute = 60_000
        midnight = 85 * DAY
        before = market_reading(dict(adx=1, efficiency=1, rv20=7), dict(ema=1), 84)
        after = market_reading(dict(adx=-1, efficiency=-1, rv20=4), dict(ema=-1), 85)
        def observe(at, prices, ticker):
            executor = ProgressiveSpotSwingExecutor(client, logger=Mock(), db_path=self.db_path)
            executor.daily_reading = Mock(return_value=before)
            client.client.get_klines.return_value = [
                [0, 0, 0, 0, p, 0, at - i*minute - 1] for i, p in enumerate(reversed(prices))
            ][::-1]
            signal = dict(asset_symbol="NEAR", quote_symbol="USDT", market_symbol="NEARUSDT",
                          current_at_ms=at, current_price=ticker, daily_market=before if at < midnight else after)
            items = executor._swing_states("NEAR", "USDT")
            executor._observe_buybacks(signal, items, {}, ticker)
            return plan_spot_strategy_action(signal, {}, {}, items, available_quote=10000)

        start = midnight - 3*minute
        self.assertIsNone(observe(start, [135], 135))
        # Incomplete response must not advance the persisted checkpoint.
        self.assertIsNone(observe(midnight + 2*minute, [114, 113, 112], 112))
        self.assertEqual(load_spot_swing("gap")["reference_state"]["buyback"]["as_of"], start)
        # The historical pullback cannot fill at today's higher price.
        self.assertIsNone(observe(midnight + 2*minute, [104, 120, 114, 113, 112], 119))
        b = load_spot_swing("gap")["reference_state"]["buyback"]
        self.assertEqual((b["armed_at"], b["peak_at"]), (start+minute, start+2*minute))
        self.assertEqual((b["peak"], b["rv"]), (120, 4))
        self.assertAlmostEqual(b["trigger"], 115.2)
        self.assertEqual(observe(midnight+3*minute, [112], 112)["reason"]["close_reason"], "peak_buyback")

    def test_long_outage_checkpoints_and_withholds_partial_page(self):
        from bot.spot_strategy import ProgressiveSpotSwingExecutor
        from core.spot_buyback import DAY, market_reading
        self.create_swing("long")
        self.add_execution("long", "sell", "sell", 10, 100, executed_at_ms=60000)
        start = 84*DAY + 60_000
        client = Mock()
        def page(*, startTime, endTime, limit, **kwargs):
            self.assertLessEqual(limit, 1000)
            return [[t, 0, 0, 0, 120 if t == start else 104, 0, t+59999]
                    for t in range(startTime, endTime, 60_000)]
        client.client.get_klines.side_effect = page
        executor = ProgressiveSpotSwingExecutor(client, logger=Mock(), db_path=self.db_path)
        for elapsed in (0, 1001, 1002):
            items = executor._swing_states("NEAR", "USDT")
            signal = dict(asset_symbol="NEAR", quote_symbol="USDT", market_symbol="NEARUSDT",
                          current_at_ms=start+elapsed*60000,
                          daily_market=market_reading(dict(adx=0, efficiency=0, rv20=4), dict(ema=0), 84))
            executor._observe_buybacks(signal, items, {}, 104)
            if elapsed == 1001:
                self.assertNotIn("buyback", items[0])
                self.assertEqual(load_spot_swing("long")["reference_state"]["buyback"]["as_of"], start+1000*60000)
        self.assertEqual(items[0]["buyback"]["peak"], 120)
        self.assertEqual(client.client.get_klines.call_args.kwargs["limit"], 2)

    def test_recovery_migration_preserves_credited_gains_and_open_inventory(self):
        upsert_portfolio_asset_policy(dict(asset_symbol="NEAR", quote_symbol="USDT",
            target_quantity=100, minimum_holding_pct=40, trading_objective="accumulate_asset"))
        for i, (sid, qty) in enumerate([("early", 12), ("loss", 8), ("credited", 13), ("repair", 11)]):
            self.create_swing(sid, objective="accumulate_asset" if sid == "credited" else "accumulate_cash")
            self.add_execution(sid, sid+"sell", "sell", 10, 10, executed_at_ms=1000)
            self.add_execution(sid, sid+"buy", "buy", qty, 100/qty, executed_at_ms=2000+i,
                               fee_amount=.25 if sid == "loss" else 0, fee_asset="NEAR",
                               reason={"action_type":"close"})
        apply_spot_swing_target_ratchet("credited")
        self.create_swing("open")
        self.add_execution("open", "pending", "sell", 10, 10, executed_at_ms=3000)
        with closing(sqlite3.connect(self.db_path)) as db:
            db.executescript("""
                DROP TABLE spot_inventory_recovery;
                UPDATE schema_migrations SET version=25 WHERE version=27;
            """)
        for _ in range(2):
            bootstrap_runtime_db(self.db_path)
            apply_spot_swing_target_ratchet("loss")
            self.assertEqual(spot_inventory_recovery("manual_spot")["NEAR", "USDT"],
                             dict(gap=1.25, trades=1., accumulation=0.))
            self.assertEqual(list_portfolio_asset_policies()[0]["target_quantity"], 103)
            self.assertEqual(load_spot_swing("open")["status"], "open")

    def test_v26_recovery_migration_rolls_back_and_preserves_settled_rows(self):
        from core.runtime_db import RuntimeDbError
        for sid in ("old", "existing", "bad"):
            self.create_swing(sid)
            self.add_execution(sid, sid+"sell", "sell", 10, 10, executed_at_ms=1000)
            self.add_execution(sid, sid+"buy", "buy", 8, 12, executed_at_ms=2000,
                               reason={"action_type":"close"})
        apply_spot_swing_target_ratchet("existing")
        with closing(sqlite3.connect(self.db_path)) as db:
            db.executescript("""
                UPDATE schema_migrations SET version=26 WHERE version=27;
                UPDATE spot_swing_executions SET reason_json='{}' WHERE execution_id='badbuy';
            """)
            with self.assertRaisesRegex(RuntimeDbError, "incomplete executions"):
                bootstrap_runtime_db(self.db_path)
            self.assertEqual(db.execute("SELECT event_key FROM spot_inventory_recovery").fetchall(), [("existing",)])
            self.assertEqual(db.execute("SELECT max(version) FROM schema_migrations").fetchone()[0], 26)
            db.execute("""UPDATE spot_swing_executions SET reason_json='{"action_type":"close"}'
                          WHERE execution_id='badbuy'""")
            db.commit()
        bootstrap_runtime_db(self.db_path)
        self.assertEqual(spot_inventory_recovery("manual_spot")["NEAR", "USDT"]["gap"], 6)

    def create_swing(
        self,
        swing_id: str,
        *,
        side: str = "sell",
        objective: str | None = "accumulate_cash",
        asset: str = "NEAR",
    ) -> dict:
        return create_spot_swing(
            {
                "swing_id": swing_id,
                "asset_symbol": asset,
                "quote_symbol": "USDT",
                "origin_side": side,
                "trading_objective": objective,
                "planned_quantity": 50,
                "reference_state": {"rolling_24h_change_pct": 9.2, "level": 2},
                "strategy_reason": {"signal": side, "base_tranche_pct": 20},
                "source": "strategy",
                "opened_at_ms": 1_000,
            },
            path=self.db_path,
        )

    def add_execution(
        self,
        swing_id: str,
        execution_id: str,
        side: str,
        quantity: float,
        price: float,
        *,
        executed_at_ms: int,
        fee_amount: float | None = None,
        fee_asset: str | None = None,
        exchange_execution_key: str | None = None,
        reason: dict | None = None,
    ) -> dict:
        return append_spot_swing_execution(
            {
                "execution_id": execution_id,
                "swing_id": swing_id,
                "venue": "binance",
                "symbol": "NEARUSDT",
                "side": side,
                "quantity": quantity,
                "price": price,
                "quote_quantity": quantity * price,
                "fee_amount": fee_amount,
                "fee_asset": fee_asset,
                "exchange_order_id": execution_id,
                "exchange_execution_key": exchange_execution_key,
                "source": "strategy",
                "reason": reason or {},
                "executed_at_ms": executed_at_ms,
            },
            path=self.db_path,
        )

    def economics(self, swing_id: str, *, current_price: float | None = None) -> dict:
        swing = load_spot_swing(swing_id, path=self.db_path)
        self.assertIsNotNone(swing)
        return calculate_swing_economics(
            swing,
            list_spot_swing_executions(swing_id, path=self.db_path),
            current_price=current_price,
        )

    def test_swing_with_one_execution_remains_open(self):
        self.create_swing("swing-one")
        self.add_execution("swing-one", "sell-one", "sell", 50, 5, executed_at_ms=2_000)

        result = self.economics("swing-one", current_price=4.5)

        self.assertEqual(result["status"], "open")
        self.assertEqual(result["remaining_quantity"], 50)
        self.assertEqual(result["realized_pnl_quote"], 0)
        self.assertEqual(result["unrealized_pnl_quote"], 25)
        self.assertEqual(result["unrealized_pnl_pct"], 10)

    def test_precomputed_economics_can_be_marked_at_a_new_price(self):
        self.create_swing("swing-mark")
        self.add_execution(
            "swing-mark",
            "sell-mark",
            "sell",
            50,
            5,
            executed_at_ms=2_000,
            fee_amount=0.25,
            fee_asset="USDT",
        )
        swing = load_spot_swing("swing-mark", path=self.db_path)
        executions = list_spot_swing_executions("swing-mark", path=self.db_path)

        expected = calculate_swing_economics(swing, executions, current_price=4.5)
        marked = mark_swing_economics(
            swing,
            calculate_swing_economics(swing, executions),
            current_price=4.5,
        )

        self.assertEqual(marked, expected)

    def test_profitable_cash_swing_accrues_retention_exactly_once(self):
        upsert_portfolio_cash_policy(20, path=self.db_path)
        self.create_swing("cash-profit")
        self.add_execution("cash-profit", "sell-profit", "sell", 50, 5, executed_at_ms=2_000)
        self.add_execution(
            "cash-profit",
            "buy-profit",
            "buy",
            50,
            4,
            executed_at_ms=3_000,
            reason={"action_type": "close", "close_reason": "profit_target"},
        )

        first = apply_spot_swing_cash_retention("cash-profit", path=self.db_path)
        replay = apply_spot_swing_cash_retention("cash-profit", path=self.db_path)
        policy = load_portfolio_cash_policy(path=self.db_path)

        self.assertEqual(first["eligible_cash_gain_quote"], 50)
        self.assertEqual(first["retained_quote"], 10)
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(policy["retained_quote_balance"], 10)

    def test_cash_positive_cleanup_loss_does_not_accrue_retention(self):
        upsert_portfolio_cash_policy(20, path=self.db_path)
        self.create_swing("cash-positive-loss")
        self.add_execution(
            "cash-positive-loss", "loss-sell", "sell", 10, 100, executed_at_ms=2_000
        )
        self.add_execution(
            "cash-positive-loss",
            "loss-buy",
            "buy",
            8,
            120,
            executed_at_ms=3_000,
            reason={"action_type": "close", "close_reason": "deep_loss_cleanup"},
        )

        economics = self.economics("cash-positive-loss")
        retention = apply_spot_swing_cash_retention(
            "cash-positive-loss", path=self.db_path
        )

        self.assertEqual(economics["realized_cash_gain_quote"], 40)
        self.assertEqual(economics["realized_pnl_quote"], -200)
        self.assertEqual(retention["eligible_cash_gain_quote"], 0)
        self.assertEqual(retention["retained_quote"], 0)
        self.assertEqual(
            load_portfolio_cash_policy(path=self.db_path)["retained_quote_balance"], 0
        )

    def test_retention_policy_change_does_not_retroactively_lock_old_profit(self):
        upsert_portfolio_cash_policy(0, path=self.db_path)
        self.create_swing("old-profit")
        self.add_execution("old-profit", "old-sell", "sell", 10, 5, executed_at_ms=2_000)
        self.add_execution(
            "old-profit",
            "old-buy",
            "buy",
            10,
            4,
            executed_at_ms=3_000,
            reason={"action_type": "close", "close_reason": "profit_target"},
        )

        settled = apply_spot_swing_cash_retention("old-profit", path=self.db_path)
        upsert_portfolio_cash_policy(20, path=self.db_path)
        replay = apply_spot_swing_cash_retention("old-profit", path=self.db_path)

        self.assertEqual(settled["retained_quote"], 0)
        self.assertEqual(replay["retained_quote"], 0)
        self.assertEqual(load_portfolio_cash_policy(path=self.db_path)["retained_quote_balance"], 0)

    def test_owner_use_releases_retained_cash_exactly_once(self):
        upsert_portfolio_cash_policy(20, path=self.db_path)
        self.create_swing("cash-for-release")
        self.add_execution("cash-for-release", "release-sell", "sell", 10, 5, executed_at_ms=2_000)
        self.add_execution(
            "cash-for-release",
            "release-buy",
            "buy",
            10,
            4,
            executed_at_ms=3_000,
            reason={"action_type": "close", "close_reason": "profit_target"},
        )
        apply_spot_swing_cash_retention("cash-for-release", path=self.db_path)

        first = consume_portfolio_retained_cash(
            1.25,
            reference_id="manual-release-1",
            use_type="release",
            path=self.db_path,
        )
        replay = consume_portfolio_retained_cash(
            1.25,
            reference_id="manual-release-1",
            use_type="release",
            path=self.db_path,
        )

        self.assertEqual(first["consumed_quote"], 1.25)
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(load_portfolio_cash_policy(path=self.db_path)["retained_quote_balance"], 0.75)

    def test_owner_can_credit_retained_cash_exactly_once(self):
        upsert_portfolio_cash_policy(20, path=self.db_path)

        first = credit_portfolio_retained_cash(
            12.5,
            reference_id="manual-lock-1",
            credit_type="manual_lock",
            path=self.db_path,
        )
        replay = credit_portfolio_retained_cash(
            12.5,
            reference_id="manual-lock-1",
            credit_type="manual_lock",
            path=self.db_path,
        )

        self.assertEqual(first["credited_quote"], 12.5)
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(load_portfolio_cash_policy(path=self.db_path)["retained_quote_balance"], 12.5)

    def test_existing_cash_policy_schema_migrates_with_zero_accrued_balance(self):
        legacy_path = Path(self.tmp.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE portfolio_cash_policies (
                    account_key TEXT PRIMARY KEY,
                    free_cash_retention_pct REAL NOT NULL DEFAULT 0,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                "INSERT INTO portfolio_cash_policies VALUES ('manual_spot', 20, 1, 1)"
            )

        bootstrap_runtime_db(legacy_path)
        policy = load_portfolio_cash_policy(path=legacy_path)

        self.assertEqual(policy["free_cash_retention_pct"], 20)
        self.assertEqual(policy["retained_quote_balance"], 0)

    def test_multiple_executions_support_partial_and_full_close(self):
        self.create_swing("swing-partial")
        self.add_execution("swing-partial", "sell-50", "sell", 50, 5, executed_at_ms=2_000)
        self.add_execution("swing-partial", "buy-20", "buy", 20, 4.5, executed_at_ms=3_000)

        partial = self.economics("swing-partial")
        self.assertEqual(partial["status"], "partially_closed")
        self.assertEqual(partial["remaining_quantity"], 30)
        self.assertEqual(load_spot_swing("swing-partial", path=self.db_path)["status"], "partially_closed")

        self.add_execution("swing-partial", "buy-15a", "buy", 15, 4, executed_at_ms=4_000)
        self.add_execution("swing-partial", "buy-15b", "buy", 15, 4.8, executed_at_ms=5_000)
        closed = self.economics("swing-partial")

        self.assertEqual(closed["status"], "closed")
        self.assertEqual(closed["remaining_quantity"], 0)
        self.assertAlmostEqual(closed["realized_pnl_quote"], 28)
        self.assertAlmostEqual(closed["realized_pnl_pct"], 11.2)
        self.assertEqual(load_spot_swing("swing-partial", path=self.db_path)["closed_at_ms"], 5_000)

    def test_terminal_sell_close_crystallizes_unrecovered_inventory_without_a_tail(self):
        self.create_swing("swing-atomic-close")
        self.add_execution(
            "swing-atomic-close",
            "sell-open",
            "sell",
            10,
            100,
            executed_at_ms=2_000,
            fee_amount=10,
            fee_asset="USDT",
        )
        self.add_execution(
            "swing-atomic-close",
            "buy-close",
            "buy",
            8,
            120,
            executed_at_ms=3_000,
            reason={"action_type": "close", "close_reason": "deep_loss_cleanup"},
        )

        result = self.economics("swing-atomic-close", current_price=120)

        self.assertEqual(result["status"], "closed")
        self.assertEqual(result["remaining_quantity"], 0)
        self.assertEqual(result["terminal_residual_quantity"], 2)
        self.assertEqual(result["unrecovered_quantity"], 2)
        self.assertEqual(result["retained_quantity"], 0)
        self.assertAlmostEqual(result["terminal_residual_pnl_quote"], -42)
        self.assertAlmostEqual(result["realized_pnl_quote"], -210)
        self.assertAlmostEqual(result["realized_cash_gain_quote"], 30)
        self.assertAlmostEqual(result["realized_net_asset_change"], -2)
        self.assertEqual(load_spot_swing("swing-atomic-close", path=self.db_path)["status"], "closed")

    def test_terminal_buy_close_folds_untradeable_asset_dust_into_treasury(self):
        self.create_swing("swing-atomic-dust", side="buy")
        self.add_execution(
            "swing-atomic-dust",
            "buy-open",
            "buy",
            0.25,
            90,
            executed_at_ms=2_000,
        )
        self.add_execution(
            "swing-atomic-dust",
            "sell-close",
            "sell",
            0.249,
            100,
            executed_at_ms=3_000,
            reason={"action_type": "close", "close_reason": "profit_target"},
        )

        result = self.economics("swing-atomic-dust", current_price=100)

        self.assertEqual(result["status"], "closed")
        self.assertEqual(result["remaining_quantity"], 0)
        self.assertAlmostEqual(result["terminal_residual_quantity"], 0.001)
        self.assertEqual(result["unrecovered_quantity"], 0)
        self.assertAlmostEqual(result["retained_quantity"], 0.001)
        self.assertAlmostEqual(result["realized_pnl_quote"], 2.5)

    def test_sell_origin_profit_and_quote_fees(self):
        self.create_swing("swing-sell")
        self.add_execution(
            "swing-sell", "sell", "sell", 50, 5, executed_at_ms=2_000, fee_amount=1, fee_asset="USDT"
        )
        self.add_execution(
            "swing-sell", "buy", "buy", 20, 4.5, executed_at_ms=3_000, fee_amount=0.2, fee_asset="USDT"
        )

        result = self.economics("swing-sell")

        self.assertAlmostEqual(result["realized_gross_pnl_quote"], 10)
        self.assertAlmostEqual(result["realized_fee_quote"], 0.6)
        self.assertAlmostEqual(result["realized_pnl_quote"], 9.4)

    def test_buy_origin_profitability(self):
        self.create_swing("swing-buy", side="buy")
        self.add_execution("swing-buy", "buy", "buy", 10, 4, executed_at_ms=2_000)
        self.add_execution("swing-buy", "sell", "sell", 5, 5, executed_at_ms=3_000)

        result = self.economics("swing-buy")

        self.assertEqual(result["remaining_quantity"], 5)
        self.assertEqual(result["realized_pnl_quote"], 5)

    def test_fee_asset_is_preserved_without_fake_quote_conversion(self):
        self.create_swing("swing-fee")
        persisted = self.add_execution(
            "swing-fee", "sell", "sell", 10, 5, executed_at_ms=2_000, fee_amount=0.01, fee_asset="BNB"
        )

        result = self.economics("swing-fee")

        self.assertEqual(persisted["fee_asset"], "BNB")
        self.assertEqual(result["fees_by_asset"], {"BNB": 0.01})
        self.assertEqual(result["unpriced_fees_by_asset"], {"BNB": 0.01})
        self.assertEqual(result["realized_fee_quote"], 0)

    def test_independent_swings_for_same_asset_do_not_blend_economics(self):
        self.create_swing("swing-profit")
        self.create_swing("swing-loss")
        self.add_execution("swing-profit", "sell-profit", "sell", 10, 5, executed_at_ms=2_000)
        self.add_execution("swing-profit", "buy-profit", "buy", 10, 4, executed_at_ms=3_000)
        self.add_execution("swing-loss", "sell-loss", "sell", 10, 3, executed_at_ms=4_000)

        swings = list_spot_swings(asset_symbol="NEAR", path=self.db_path)

        self.assertEqual(len(swings), 2)
        self.assertEqual(self.economics("swing-profit")["realized_pnl_quote"], 10)
        self.assertEqual(self.economics("swing-loss", current_price=4)["unrealized_pnl_quote"], -10)

    def test_capacity_cleanup_mark_is_unique_per_asset(self):
        self.create_swing("near-first")
        self.create_swing("near-second")
        self.create_swing("dot-first", asset="DOT")

        first = ensure_spot_capacity_cleanup_mark(
            "near-first",
            {"marked_at_ms": 10, "required_reverse_level": 1},
            path=self.db_path,
        )
        duplicate = ensure_spot_capacity_cleanup_mark(
            "near-second",
            {"marked_at_ms": 20, "required_reverse_level": 1},
            path=self.db_path,
        )
        other_asset = ensure_spot_capacity_cleanup_mark(
            "dot-first",
            {"marked_at_ms": 30, "required_reverse_level": 1},
            path=self.db_path,
        )

        self.assertEqual(first["swing_id"], "near-first")
        self.assertEqual(duplicate["swing_id"], "near-first")
        self.assertEqual(other_asset["swing_id"], "dot-first")
        self.assertNotIn(
            "capacity_cleanup_mark",
            load_spot_swing("near-second", path=self.db_path)["reference_state"],
        )

    def test_portfolio_average_cost_is_not_used_for_swing_pnl(self):
        swing = self.create_swing("swing-own-economics")
        swing["portfolio_average_cost"] = 1.997
        self.add_execution("swing-own-economics", "sell", "sell", 50, 5, executed_at_ms=2_000)
        self.add_execution("swing-own-economics", "buy", "buy", 50, 4.6, executed_at_ms=3_000)

        result = calculate_swing_economics(
            swing,
            list_spot_swing_executions("swing-own-economics", path=self.db_path),
        )

        self.assertAlmostEqual(result["realized_pnl_quote"], 20)

    def test_accumulate_cash_realizes_quote_gain_without_target_ratchet(self):
        swing = self.create_swing("swing-cash", objective="accumulate_cash")
        self.add_execution("swing-cash", "cash-sell", "sell", 100, 5, executed_at_ms=2_000)
        self.add_execution("swing-cash", "cash-buy", "buy", 100, 4.5, executed_at_ms=3_000)

        result = self.economics("swing-cash")
        ratchet = calculate_target_ratchet(
            swing,
            result,
            target_quantity=1_000,
            minimum_holding_pct=80,
        )

        self.assertEqual(result["status"], "closed")
        self.assertAlmostEqual(result["realized_cash_gain_quote"], 50)
        self.assertAlmostEqual(result["realized_net_asset_change"], 0)
        self.assertAlmostEqual(result["realized_asset_gain"], 0)
        self.assertAlmostEqual(result["target_ratchet_quantity"], 0)
        self.assertAlmostEqual(ratchet["next_target_quantity"], 1_000)
        self.assertAlmostEqual(ratchet["next_protected_floor_quantity"], 800)

    def test_accumulate_asset_realizes_net_asset_gain_and_proposes_upward_ratchet(self):
        swing = self.create_swing("swing-asset", objective="accumulate_asset")
        self.add_execution("swing-asset", "asset-sell", "sell", 100, 5, executed_at_ms=2_000)
        self.add_execution(
            "swing-asset",
            "asset-buy",
            "buy",
            105,
            4.5,
            executed_at_ms=3_000,
            fee_amount=0.2,
            fee_asset="NEAR",
        )

        result = self.economics("swing-asset")
        ratchet = calculate_target_ratchet(
            swing,
            result,
            target_quantity=1_000,
            minimum_holding_pct=80,
        )

        self.assertEqual(result["status"], "closed")
        self.assertAlmostEqual(result["realized_cash_gain_quote"], 27.5)
        self.assertAlmostEqual(result["realized_net_asset_change"], 4.8)
        self.assertAlmostEqual(result["realized_net_asset_change_pct"], 4.8)
        self.assertAlmostEqual(result["realized_asset_gain"], 4.8)
        self.assertAlmostEqual(result["target_ratchet_quantity"], 4.8)
        self.assertAlmostEqual(ratchet["previous_target_quantity"], 1_000)
        self.assertAlmostEqual(ratchet["next_target_quantity"], 1_004.8)
        self.assertAlmostEqual(ratchet["next_protected_floor_quantity"], 803.84)

        self.assertEqual(list_portfolio_asset_policies(path=self.db_path), [])

    def test_accumulate_asset_ratchet_never_reduces_target(self):
        swing = self.create_swing(
            "swing-asset-loss",
            side="buy",
            objective="accumulate_asset",
        )
        self.add_execution("swing-asset-loss", "loss-buy", "buy", 100, 5, executed_at_ms=2_000)
        self.add_execution("swing-asset-loss", "loss-sell", "sell", 101, 4, executed_at_ms=3_000)

        result = self.economics("swing-asset-loss")
        ratchet = calculate_target_ratchet(
            swing,
            result,
            target_quantity=1_000,
            minimum_holding_pct=80,
        )

        self.assertEqual(result["status"], "closed")
        self.assertAlmostEqual(result["realized_cash_gain_quote"], -96)
        self.assertAlmostEqual(result["realized_net_asset_change"], -1)
        self.assertAlmostEqual(result["realized_asset_gain"], 0)
        self.assertAlmostEqual(ratchet["next_target_quantity"], 1_000)
        self.assertAlmostEqual(ratchet["next_protected_floor_quantity"], 800)

    def test_manual_spot_intent_remains_valid_without_swing(self):
        intent = create_spot_order_intent(
            {
                "intent_id": "manual-intent",
                "client_order_id": "scrooge-manual-intent",
                "symbol": "NEARUSDT",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "side": "buy",
                "requested_quantity": 1,
                "estimated_price": 4,
                "estimated_quote_value": 4,
            },
            path=self.db_path,
        )

        self.assertEqual(intent["source"], "manual")
        self.assertIsNone(intent["swing_id"])
        self.assertEqual(intent["reason"], {})

    def test_legacy_policy_update_preserves_existing_trading_objective(self):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1_000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )

        updated = upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1_100,
                "minimum_holding_pct": 75,
            },
            path=self.db_path,
        )

        self.assertEqual(updated["trading_objective"], "accumulate_asset")

    def test_policy_objective_update_synchronizes_only_nonclosed_swings(self):
        self.create_swing("objective-open")
        self.add_execution("objective-open", "open-sell", "sell", 50, 5, executed_at_ms=2_000)

        self.create_swing("objective-partial")
        self.add_execution("objective-partial", "partial-sell", "sell", 50, 5, executed_at_ms=3_000)
        self.add_execution("objective-partial", "partial-buy", "buy", 10, 4, executed_at_ms=4_000)

        self.create_swing("objective-closed")
        self.add_execution("objective-closed", "closed-sell", "sell", 50, 5, executed_at_ms=5_000)
        self.add_execution("objective-closed", "closed-buy", "buy", 50, 4, executed_at_ms=6_000)

        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1_000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )

        self.assertEqual(
            load_spot_swing("objective-open", path=self.db_path)["trading_objective"],
            "accumulate_asset",
        )
        self.assertEqual(
            load_spot_swing("objective-partial", path=self.db_path)["trading_objective"],
            "accumulate_asset",
        )
        self.assertEqual(
            load_spot_swing("objective-partial", path=self.db_path)["status"],
            "partially_closed",
        )
        self.assertEqual(
            load_spot_swing("objective-closed", path=self.db_path)["trading_objective"],
            "accumulate_cash",
        )
        self.assertEqual(load_spot_swing("objective-closed", path=self.db_path)["status"], "closed")

    def test_bootstrap_reconciles_existing_open_swing_with_policy_objective(self):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1_000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )
        self.create_swing("bootstrap-objective-open", objective="accumulate_cash")

        bootstrap_runtime_db(self.db_path)

        self.assertEqual(
            load_spot_swing("bootstrap-objective-open", path=self.db_path)["trading_objective"],
            "accumulate_asset",
        )

    def test_policy_update_without_objective_does_not_rewrite_open_swings(self):
        self.create_swing("legacy-objective-open", objective="accumulate_cash")
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1_000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )

        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                "UPDATE spot_swings SET trading_objective = 'accumulate_cash' WHERE swing_id = 'legacy-objective-open'"
            )
            connection.commit()

        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1_100,
                "minimum_holding_pct": 75,
            },
            path=self.db_path,
        )

        self.assertEqual(
            load_spot_swing("legacy-objective-open", path=self.db_path)["trading_objective"],
            "accumulate_cash",
        )

    def test_duplicate_exchange_execution_is_idempotent_and_conflicts_are_rejected(self):
        self.create_swing("swing-dedup")
        first = self.add_execution(
            "swing-dedup",
            "execution-one",
            "sell",
            10,
            5,
            executed_at_ms=2_000,
            exchange_execution_key="binance:NEARUSDT:trade:77",
        )
        replay = self.add_execution(
            "swing-dedup",
            "execution-retry",
            "sell",
            10,
            5,
            executed_at_ms=2_001,
            exchange_execution_key="binance:NEARUSDT:trade:77",
        )

        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["execution_id"], "execution-one")
        self.assertEqual(len(list_spot_swing_executions("swing-dedup", path=self.db_path)), 1)

        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.add_execution(
                "swing-dedup",
                "execution-conflict",
                "sell",
                10,
                6,
                executed_at_ms=2_002,
                exchange_execution_key="binance:NEARUSDT:trade:77",
            )

    def test_bulk_execution_read_matches_individual_swing_reads(self):
        self.create_swing("bulk-one")
        self.create_swing("bulk-two")
        self.add_execution("bulk-one", "bulk-one-open", "sell", 10, 5, executed_at_ms=2_000)
        self.add_execution("bulk-one", "bulk-one-close", "buy", 10, 4, executed_at_ms=3_000)
        self.add_execution("bulk-two", "bulk-two-open", "sell", 5, 6, executed_at_ms=2_500)

        result = list_spot_swing_executions_bulk(
            ["bulk-one", "bulk-two", "missing", "bulk-one"],
            path=self.db_path,
        )

        self.assertEqual(result["bulk-one"], list_spot_swing_executions("bulk-one", path=self.db_path))
        self.assertEqual(result["bulk-two"], list_spot_swing_executions("bulk-two", path=self.db_path))
        self.assertEqual(result["missing"], [])


class SpotSwingMigrationTests(unittest.TestCase):
    def test_existing_treasury_and_manual_intent_survive_additive_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            with closing(sqlite3.connect(db_path)) as connection:
                connection.executescript(
                    """
                    CREATE TABLE portfolio_accounts (
                        account_key TEXT PRIMARY KEY, name TEXT NOT NULL, account_type TEXT NOT NULL,
                        base_currency TEXT NOT NULL, archived INTEGER NOT NULL,
                        created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL
                    );
                    CREATE TABLE portfolio_transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT NOT NULL UNIQUE,
                        account_key TEXT NOT NULL, executed_at_ms INTEGER NOT NULL,
                        executed_at_text TEXT NOT NULL, tx_type TEXT NOT NULL, asset_symbol TEXT NOT NULL,
                        quote_symbol TEXT NOT NULL, quantity REAL NOT NULL, price REAL, fee_amount REAL,
                        fee_asset TEXT, source TEXT NOT NULL, status TEXT NOT NULL, note TEXT,
                        external_order_id TEXT, custody_location TEXT NOT NULL DEFAULT 'unassigned',
                        source_custody TEXT, destination_custody TEXT, payload_json TEXT NOT NULL,
                        created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL
                    );
                    CREATE TABLE portfolio_asset_policies (
                        account_key TEXT NOT NULL, asset_symbol TEXT NOT NULL, quote_symbol TEXT NOT NULL,
                        target_quantity REAL NOT NULL, minimum_holding_pct REAL NOT NULL,
                        created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL,
                        PRIMARY KEY (account_key, asset_symbol, quote_symbol)
                    );
                    CREATE TABLE spot_order_intents (
                        intent_id TEXT PRIMARY KEY, account_key TEXT NOT NULL, venue TEXT NOT NULL,
                        symbol TEXT NOT NULL, asset_symbol TEXT NOT NULL, quote_symbol TEXT NOT NULL,
                        side TEXT NOT NULL, requested_quantity REAL NOT NULL, estimated_price REAL NOT NULL,
                        estimated_quote_value REAL NOT NULL, available_quote_quantity REAL,
                        available_asset_quantity REAL, protected_floor_quantity REAL,
                        policy_sellable_quantity REAL, projected_holding_quantity REAL, status TEXT NOT NULL,
                        command_id TEXT UNIQUE, client_order_id TEXT NOT NULL UNIQUE, exchange_order_id TEXT,
                        executed_quantity REAL, executed_quote_quantity REAL, average_price REAL,
                        fee_amount REAL, fee_asset TEXT, error TEXT, request_json TEXT NOT NULL,
                        result_json TEXT, created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL
                    );
                    INSERT INTO portfolio_accounts VALUES
                        ('manual_spot', 'Manual Spot', 'spot', 'USDT', 0, 1, 1);
                    INSERT INTO portfolio_transactions VALUES
                        (1, 'opening-near', 'manual_spot', 1000, '2026-01-01 00:00:01', 'buy',
                         'NEAR', 'USDT', 1000, 1.997, 0, 'USDT', 'manual', 'settled', NULL,
                         NULL, 'binance', NULL, NULL, '{}', 1, 1);
                    INSERT INTO portfolio_asset_policies VALUES
                        ('manual_spot', 'NEAR', 'USDT', 1000, 80, 1, 1);
                    INSERT INTO spot_order_intents (
                        intent_id, account_key, venue, symbol, asset_symbol, quote_symbol, side,
                        requested_quantity, estimated_price, estimated_quote_value,
                        available_quote_quantity, available_asset_quantity, protected_floor_quantity,
                        policy_sellable_quantity, projected_holding_quantity, status, command_id,
                        client_order_id, exchange_order_id, executed_quantity, executed_quote_quantity,
                        average_price, fee_amount, fee_asset, error, request_json, result_json,
                        created_at_ms, updated_at_ms
                    ) VALUES (
                        'legacy-intent', 'manual_spot', 'binance', 'NEARUSDT', 'NEAR', 'USDT',
                        'sell', 10, 5, 50, 0, 10, 800, 200, 990, 'previewed', NULL,
                        'legacy-client-id', NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                        '{"intent_id":"legacy-intent"}', NULL, 1, 1
                    );
                    """
                )

            bootstrap_runtime_db(db_path)

            transactions = list_portfolio_transactions(path=db_path)
            policies = list_portfolio_asset_policies(path=db_path)
            intent = load_spot_order_intent("legacy-intent", path=db_path)

            self.assertEqual(len(transactions), 1)
            self.assertEqual(transactions[0]["quantity"], 1000)
            self.assertEqual(transactions[0]["price"], 1.997)
            self.assertEqual(policies[0]["target_quantity"], 1000)
            self.assertEqual(policies[0]["minimum_holding_pct"], 80)
            self.assertEqual(policies[0]["trading_objective"], "accumulate_cash")
            self.assertEqual(intent["source"], "manual")
            self.assertIsNone(intent["swing_id"])
            self.assertEqual(list_spot_swings(path=db_path), [])


if __name__ == "__main__":
    unittest.main()
