from datetime import UTC, datetime
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import yaml

from bot.futures_regime import DailyRegime
from core import engine
from core.futures_regime import DAY, SEED, allocation, daily_votes, daily_outlook


class FuturesRegimeTests(TestCase):
    def test_preview_uses_execution_margin_cap_before_directional_sizing(self):
        from api.services.state_service import resolve_daily_market
        from bot.trade import adjust_qty_to_margin
        client = Mock()
        client.futures_account.return_value = {"availableBalance": "10000"}
        for qty in (None, .1, 1.):
            cfg = dict(self.cfg, qty=qty)
            base = adjust_qty_to_margin("BTCUSDT", .3 if qty is None else qty, 100000, 3, client=client)
            state = {"daily_market": dict(day=int(datetime.now(UTC).timestamp())//86400, directions=[1,0,0])}
            market = resolve_daily_market(cfg, state, 100000, 10000)
            for side, weight in [("long", .875), ("short", .625)]:
                self.assertAlmostEqual(market[side]["estimated_size"], base * weight)
                self.assertAlmostEqual(market[side]["estimated_margin"], base * weight * 100000 / 3)

    def test_daily_alignment_and_integrity(self):
        rows = [[s, n, n+1, n-1, n, 1, s+DAY-1]
                for n,s in enumerate(range(SEED,SEED+60*DAY,DAY),100)]
        end = SEED+60*DAY
        result = dict(daily_votes(rows,end))
        self.assertEqual(min(result), SEED+55*DAY)
        self.assertEqual(result[end], (1,1,1))
        self.assertEqual(dict(daily_votes(rows[:-1],end-DAY))[end-DAY],result[end-DAY])
        for bad in (rows[:-1], rows+[rows[-1]], [rows[1],*rows[1:]]):
            with self.assertRaises(ValueError):
                list(daily_votes(bad,end))

    @patch("bot.futures_regime.time.time", return_value=SEED/1000)
    def test_stale_cache_or_tick_blocks(self, now):
        feed = DailyRegime(Mock())
        self.assertIsNone(feed.votes("2020-01-01"))
        feed.current = (SEED,(0,0,0))
        self.assertEqual(feed.votes("2020-01-01 00:00:00"),(0,0,0))
        self.assertIsNone(feed.votes("2019-12-31 23:59:59"))
        now.return_value += 86400
        self.assertIsNone(feed.votes("2020-01-01"))
        self.assertIsNone(feed.votes("2020-01-02"))

    def test_grid_and_direction(self):
        for votes, weight in [((-1,-1,-1),.5),((-1,0,0),.625),((0,0,0),.75),
                              ((1,-1,1),.875),((1,1,0),1),((1,0,-1),0)]:
            self.assertEqual(allocation(votes,"long")[1],weight)
            self.assertEqual(allocation(tuple(-v for v in votes),"short")[1],weight)

    def setUp(self):
        self.cfg = yaml.safe_load((Path(__file__).parents[1]/"config/live.yaml").read_text())
        self.submit = self.enterContext(patch.object(engine.futures,"submit_entry"))
        self.qty = self.enterContext(patch.object(engine,"compute_qty",return_value=8))
        self.emit = self.enterContext(patch.object(engine,"emit_event"))
        self.enterContext(patch.object(engine,"save_state"))
        self.enterContext(patch.object(engine,"can_open_trade",return_value=True))
        self.enterContext(patch.object(engine,"_debug_entry_trace_enabled",return_value=False))

    def tick(self, side, votes, *, missing_feed=False, atr=1):
        cfg = self.cfg
        state = {"position":None}
        if side:
            state["manual_trade_suggestion"] = dict(side=side,requested_at=datetime.now(UTC).isoformat())
        processor = engine.initialize_realtime_strategy_processor(
            live=True, initial_balance=1000, qty=None, symbol=cfg["symbol"], leverage=3,
            use_full_balance=True, fee_rate=.0005, state=state, use_state=False, enable_logs=False,
            allow_entries=True, execution_mode="simulated",runtime_mode="live",
            indicator_inputs=cfg["indicator_inputs"], intervals=cfg["intervals"],
            regime_votes=None if missing_feed else lambda ts:votes, **cfg["params"])
        tick = engine.DiscreteRowSnapshot(None,100,101,110,105,atr,50,90,"2026-01-01","2026-01-01")
        processor.on_row(tick,processor.runtime)
        return state

    def test_missing_feed_never_falls_back_to_rsi(self):
        self.tick(None, None, missing_feed=True)
        self.assertEqual(self.emit.call_args.kwargs["regime"], "Unavailable")
        self.submit.assert_not_called()

    def test_automatic_and_manual_use_full_margin_quantity(self):
        for side,size in [(None,7),("buy",7),("sell",5)]:
            self.submit.reset_mock()
            self.tick(side,(1,0,0))
            self.submit.assert_called_once()
            position = self.submit.call_args.args[2]
            self.assertEqual(position["size"],size)
            self.assertEqual(position["stake_mode"], "Low confidence (62.5%)" if side=="sell" else "High confidence (87.5%)")
        self.tick("buy",(0,0,0))
        self.assertEqual(self.submit.call_args.args[2]["size"],6)

    def test_block_before_margin_and_consume_manual_request(self):
        for votes in [(1,-1,0),None]:
            self.tick(None,votes)
            self.assertEqual(self.emit.call_args.kwargs["code"],"entry_skipped_regime")
        self.qty.assert_not_called()
        self.submit.assert_not_called()

    def test_manual_sizing_applies_side_effects_for_all_readings(self):
        from itertools import product
        for votes in product((-1,0,1), repeat=3):
            outlook = daily_outlook(votes)
            for side, direction in (("long",1),("short",-1)):
                expected = max(50,min(100,75 + 12.5*direction*sum(votes)))
                self.assertEqual(outlook[side]["manual_pct"],expected)
                if sum(votes)==0:
                    self.assertEqual(outlook[side]["manual_label"],"Neutral")
                    self.assertEqual(outlook[side]["automatic_pct"],0 if any(votes) else 75)

    def test_manual_entry_when_auto_paused(self):
        for votes,qty in [((1,-1,0),6),(None,4)]:
            for side in ("buy","sell"):
                self.submit.reset_mock()
                state = self.tick(side,votes)
                self.assertIsNone(state.get("manual_trade_suggestion"))
                self.submit.assert_called_once()
                self.assertEqual(self.submit.call_args.args[2]["size"],qty)
                self.assertEqual(self.submit.call_args.args[2]["entry_market"]["label"],
                                 "Neutral" if votes else "Unavailable")

    def test_liquidation_guard_is_preserved(self):
        self.tick("sell",(-1,-1,0),atr=20)
        self.submit.assert_not_called()
        self.assertEqual(self.emit.call_args.kwargs["code"],"entry_skipped_liquidation_guard")
