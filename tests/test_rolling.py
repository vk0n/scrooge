import csv
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from backtest.rolling import FuturesReplay, SpotReplay, run, windows
from backtest.spot_engine import SpotPortfolioBacktester, equal_weight_start
from backtest.spot_market_data import BinanceSpotHistoricalAdapter, SpotCandle
from backtest.spot_reporting import build_spot_backtest_report
from core.futures_regime import DAY, SEED
from core.market_events import IndicatorSnapshotEvent, PriceTickEvent, write_market_event_stream
from core.spot_buyback import market_reading
from tests.test_spot_backtest import asset, dataset, scenario


class RollingTests(unittest.TestCase):
    def test_recovery_uses_marked_target_weights(self):
        cfg = scenario((asset("AAA"), asset("BBB")), hours=4)
        history = dataset(cfg, lambda symbol, _: 100 if symbol == "AAA" else 300)
        engine = SpotPortfolioBacktester(cfg, history)
        engine.assets["AAA"].recovery_gap = 20
        report = build_spot_backtest_report(engine.run())
        self.assertAlmostEqual(report["portfolio"]["recovery_gap_pct"], 5.)

    def test_standard_runner_injects_daily_votes_into_realtime_replay(self):
        from backtest.runner import build_backtest_config, run_backtest
        from unittest.mock import Mock
        cfg = yaml.safe_load(Path("config/backtest.yaml").read_text())
        cfg.update(enable_plot=False, agg_trade_exact_progress=False,
                   backtest_period_start_time="2020-03-01", backtest_period_end_time="2020-03-04")
        bars = [SpotCandle(t, t+DAY-1, 100, 100, 100, 100, 1) for t in range(SEED, SEED+62*DAY, DAY)]
        class ReplayStarted(Exception):
            pass
        runner = Mock(side_effect=ReplayStarted)
        with TemporaryDirectory() as tmp, patch.object(BinanceSpotHistoricalAdapter, "daily_candles", return_value=bars):
            config = build_backtest_config(cfg, chart_dataset_path=Path(tmp)/"data.csv",
                                           event_log_path=Path(tmp)/"events.jsonl")
            with self.assertRaises(ReplayStarted):
                run_backtest(config, market_event_strategy_runner=runner, technical_logger=Mock())
            votes = runner.call_args.kwargs["regime_votes"]
            self.assertEqual(votes("2020-03-03 23:59:59"), (0,0,0))
            self.assertIsNone(votes("2020-03-04 00:00:00"))

    def test_exclusive_end_and_calendar_starts(self):
        start = date(2021, 10, 1)
        self.assertEqual(len(list(windows(start, start + timedelta(days=1095)))), 731)
        periods = list(windows(start, date(2026, 9, 29), step="monthly"))
        self.assertEqual(len(periods), 48)
        self.assertEqual(periods[-1], (date(2025, 9, 1), date(2026, 9, 1)))
        months = windows(date(2024, 1, 31), date(2024, 4, 1), 1, "monthly")
        self.assertEqual([d.day for d, _ in months], [31, 29, 31])

    def test_spot_resets_cash_inventory_and_target_at_each_start(self):
        cfg = scenario((asset("AAA"),), hours=72)
        history = dataset(cfg, lambda _, hour: 100 if hour < 24 else 110)
        replay = SpotReplay(cfg, history, 1000)
        periods = list(windows(cfg.start.date(), cfg.end.date(), 2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rolling.csv"
            run(replay, periods, path, 2)
            with path.open() as f:
                rows = list(csv.DictReader(f))
        for row in rows:
            self.assertAlmostEqual(float(row["initial_value"]), 1000)
        self.assertEqual([round(float(row["hodl_pct"])) for row in rows], [10, 0])
        self.assertEqual(replay(*periods[0]), replay(*periods[0]))

    def test_spot_daily_alignment_capacity_and_unavailable_start(self):
        cfg = scenario((asset("AAA"),), hours=48)
        history = dataset(cfg, lambda _, hour: 100 if hour < 0 else 110)
        start = int(cfg.start.timestamp()*1000)
        with TemporaryDirectory() as tmp:
            adapter = BinanceSpotHistoricalAdapter(tmp)
            def daily(pair, last):
                rows = []
                for n in range(-70, 2):
                    t = start+n*DAY
                    value = 200+n if n < 0 else 10
                    rows.append(SpotCandle(t, t+DAY-1, value, value, value, value, 1))
                return rows
            with patch.object(adapter, "daily_candles", side_effect=daily):
                history.daily_market.update(adapter._daily_market(cfg))
        engine = SpotPortfolioBacktester(cfg, history)
        candles = history.candles["AAA"]
        first = engine._signal_for("AAA", candles[cfg.warmup_candles])
        following = engine._signal_for("AAA", candles[cfg.warmup_candles+23])
        self.assertEqual(first["daily_market"]["limit"], 5)
        self.assertIsNone(following["daily_market"]["limit"])
        self.assertEqual(first["effect_multiplier"], .25)
        history.unavailable_open_times["AAA"] = frozenset({start})
        with self.assertRaisesRegex(ValueError, "Missing opening price"):
            equal_weight_start(cfg, history, 1000)

    def test_next_open_cannot_fill_above_trigger(self):
        cfg = scenario((asset("AAA"),), hours=6, starting_usdt=0)
        history = dataset(cfg, lambda _, hour: 100 if hour < 0 or hour == 2 else 110)
        result = SpotPortfolioBacktester(cfg, history).run()
        self.assertEqual(result.swings[0]["status"], "open")
        self.assertTrue(any("trigger" in row["reason"] for row in result.rejections))

    def test_realtime_futures_uses_closed_daily_spot_votes(self):
        start, end = date(2020, 3, 1), date(2020, 3, 4)
        bars = [SpotCandle(t, t+DAY-1, 100, 100, 100, 100, 1) for t in range(SEED, SEED+62*DAY, DAY)]
        cfg = yaml.safe_load(Path("config/backtest.yaml").read_text())
        cfg["indicator_inputs"] = dict.fromkeys(("ema", "bb", "rsi", "atr"), "closed")
        events = []
        for i in range(3):
            day = start + timedelta(days=i)
            events.extend([
                IndicatorSnapshotEvent("BTCUSDT", f"{day} 00:00:00", "discrete_snapshot",
                                       dict(EMA=90, RSI=50, BBL=101, BBM=105, BBU=110, ATR=1)),
                PriceTickEvent("BTCUSDT", f"{day} 00:00:01", 100),
                PriceTickEvent("BTCUSDT", f"{day} 00:00:02", 102),
            ])
        with TemporaryDirectory() as tmp, patch.object(BinanceSpotHistoricalAdapter, "daily_candles", return_value=bars):
            config = Path(tmp) / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            path = write_market_event_stream(Path(tmp) / "events.jsonl", events)
            replay = FuturesReplay.load(config, path, start, end, tmp)
            self.assertEqual(replay.votes(start), (0, 0, 0))
            self.assertIsNone(replay.votes(end))
            with patch("core.engine.allocation", return_value=("Neutral", .75)) as allocation:
                results = [replay(a, b) for a, b in windows(start, end, 2)]
            self.assertEqual(results[0], results[1])
            self.assertTrue(allocation.called)
            self.assertEqual(allocation.call_args.args[0], (0, 0, 0))

    def test_adaptive_peak_close_and_inventory_settlement(self):
        cfg = scenario((asset("AAA", minimum=40),), hours=24*96, starting_usdt=0, fee_rate=.001)
        def prices(_, hour):
            if hour < 0:
                return 100
            if hour < 24:
                return 110
            if hour < 24*91:
                return 111
            return 120 if hour < 24*92 else 114

        history = dataset(cfg, prices)
        first = int(cfg.start.timestamp()*1000)//DAY
        history.daily_market["AAA"] = {
            day: market_reading(dict(rv20=4, adx=0, efficiency=0), dict(ema=0), day)
            for day in range(first, first+97)
        }
        engine = SpotPortfolioBacktester(cfg, history)
        result = engine.run()
        swing = result.swings[0]
        self.assertEqual(swing["close_reason"], "peak_buyback")
        snapshot = swing["close_context"]["buyback"]
        self.assertEqual(snapshot["peak"], 120)
        self.assertEqual(snapshot["initial"], 6)
        self.assertEqual(snapshot["armed_at"], swing["opened_at_ms"] + 56*DAY)
        control = SpotPortfolioBacktester(replace(cfg, initial_goal_policy="fixed"), history).run().swings[0]
        self.assertEqual(control["close_context"]["buyback"]["armed_at"], control["opened_at_ms"] + 49*DAY)
        sell, buy = swing["executions"]
        self.assertLessEqual(buy["quote_quantity"] * 1.001, sell["quote_quantity"] * .999)
        state = engine.assets["AAA"]
        self.assertGreater(state.recovery_gap, 0)
        self.assertEqual(state.target_quantity, 100)
        report = build_spot_backtest_report(result)
        self.assertEqual(report["per_asset"]["AAA"]["final"]["recovery_gap"], state.recovery_gap)
        gap = state.recovery_gap
        self.assertEqual(state.settle_inventory(gap/2, accumulation=True), 0)
        self.assertAlmostEqual(state.settle_inventory(gap), gap/2)
        self.assertEqual(state.recovery_gap, 0)
