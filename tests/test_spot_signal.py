import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bot.spot_signal import RollingSpotSignalMonitor
from core.runtime_db import (
    bootstrap_runtime_db,
    load_spot_signal_snapshot,
    upsert_portfolio_asset_policy,
)
from core.spot_signal import ROLLING_WINDOW_MS, SpotSignalConfig, evaluate_rolling_24h_opportunity
from core.spot_strategy import finalize_spot_strategy_signal


class FakeTickerClient:
    def __init__(self, tickers):
        self.tickers = tickers
        self.calls = []
        self.rules_calls = 0

    def get_exchange_info(self):
        self.rules_calls += 1
        return {"symbols": [
            {"symbol": symbol, "quoteAsset": "USDT", "status": "TRADING",
             "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.01"}]}
            for symbol in self.tickers
        ]}

    def get_ticker(self, **kwargs):
        self.calls.append(kwargs)
        return self.tickers[kwargs["symbol"]]

def rolling_ticker(open_price: float, last_price: float) -> dict:
    return {
        "openPrice": str(open_price),
        "lastPrice": str(last_price),
        "openTime": 1_000,
        "closeTime": 1_000 + ROLLING_WINDOW_MS,
    }


class SpotSignalDomainTests(unittest.TestCase):
    def evaluate(self, current_price: float) -> dict:
        return evaluate_rolling_24h_opportunity(
            current_price=current_price,
            reference_price=100,
            current_at_ms=1_000 + ROLLING_WINDOW_MS,
            reference_at_ms=1_000,
        )

    def test_default_levels_create_progressive_sell_opportunities(self):
        expectations = [
            (101.9, 0, 0, 0),
            (102, 1, 10, 0),
            (103, 2, 20, 0),
            (104, 3, 30, 0),
            (106, 4, 40, 0),
        ]

        for price, level, tranche, accumulation_tranche in expectations:
            with self.subTest(price=price):
                result = self.evaluate(price)
                self.assertEqual(result["opportunity"], "hold" if level == 0 else "sell")
                self.assertEqual(result["level"], level)
                self.assertEqual(result["base_tranche_pct"], tranche)
                self.assertEqual(result["accumulation_tranche_pct"], accumulation_tranche)

    def test_negative_move_creates_buy_opportunity(self):
        result = self.evaluate(96)

        self.assertEqual(result["opportunity"], "buy")
        self.assertEqual(result["level"], 3)
        self.assertEqual(result["accumulation_tranche_pct"], 5)
        self.assertEqual(result["base_tranche_pct"], 30)
        self.assertAlmostEqual(result["rolling_change_pct"], -4)

    def test_accumulation_levels_are_evaluated_independently(self):
        config = SpotSignalConfig(
            levels_pct=(2, 3, 4, 6),
            base_tranches_pct=(10, 20, 30, 40),
            accumulation_levels_pct=(4, 6, 8, 12),
            accumulation_tranches_pct=(1, 3, 5, 10),
        )
        signal = evaluate_rolling_24h_opportunity(
            current_price=96,
            reference_price=100,
            current_at_ms=1_000 + ROLLING_WINDOW_MS,
            reference_at_ms=1_000,
            config=config,
        )

        self.assertEqual(signal["level"], 3)
        self.assertEqual(signal["accumulation_level"], 1)
        self.assertEqual(signal["accumulation_tranche_pct"], 1)

        cash_signal = finalize_spot_strategy_signal(
            signal,
            {"trading_objective": "accumulate_cash", "minimum_holding_pct": 80},
            execution_enabled=True,
        )
        asset_signal = finalize_spot_strategy_signal(
            signal,
            {"trading_objective": "accumulate_asset", "minimum_holding_pct": 80},
            execution_enabled=True,
        )

        self.assertEqual((cash_signal["opportunity"], cash_signal["level"]), ("buy", 3))
        self.assertEqual((asset_signal["opportunity"], asset_signal["level"]), ("buy", 3))
        self.assertEqual(asset_signal["levels_pct"], [2.0, 3.0, 4.0, 6.0])
        self.assertEqual(asset_signal["accumulation_level"], 1)
        self.assertEqual(asset_signal["final_tranche_pct"], 30)

    def test_accumulation_buy_waits_for_its_first_level(self):
        config = SpotSignalConfig(
            accumulation_levels_pct=(4, 6, 8, 12),
        )
        signal = evaluate_rolling_24h_opportunity(
            current_price=97,
            reference_price=100,
            current_at_ms=1_000 + ROLLING_WINDOW_MS,
            reference_at_ms=1_000,
            config=config,
        )

        finalized = finalize_spot_strategy_signal(
            signal,
            {"trading_objective": "accumulate_asset", "minimum_holding_pct": 80},
            execution_enabled=True,
        )

        self.assertEqual(signal["opportunity"], "buy")
        self.assertEqual(finalized["opportunity"], "buy")
        self.assertEqual(finalized["level"], 2)
        self.assertEqual(finalized["accumulation_level"], 0)

    def test_accumulate_asset_sell_keeps_bargain_levels(self):
        config = SpotSignalConfig(accumulation_levels_pct=(4, 6, 8, 12))
        signal = evaluate_rolling_24h_opportunity(
            current_price=104,
            reference_price=100,
            current_at_ms=1_000 + ROLLING_WINDOW_MS,
            reference_at_ms=1_000,
            config=config,
        )

        finalized = finalize_spot_strategy_signal(
            signal,
            {"trading_objective": "accumulate_asset", "minimum_holding_pct": 80},
            execution_enabled=True,
        )

        self.assertEqual((finalized["opportunity"], finalized["level"]), ("sell", 3))
        self.assertEqual(finalized["levels_pct"], [2.0, 3.0, 4.0, 5.0])

    def test_reference_must_be_approximately_24_hours_old(self):
        with self.assertRaisesRegex(ValueError, "approximately 24 hours"):
            evaluate_rolling_24h_opportunity(
                current_price=110,
                reference_price=100,
                current_at_ms=1_000 + 60 * 60 * 1000,
                reference_at_ms=1_000,
            )

    def test_config_rejects_misaligned_or_unsorted_levels(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            SpotSignalConfig(levels_pct=(5, 8), base_tranches_pct=(10,))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            SpotSignalConfig(levels_pct=(8, 5), base_tranches_pct=(10, 20))
        with self.assertRaisesRegex(ValueError, "accumulation levels.*same length"):
            SpotSignalConfig(
                accumulation_levels_pct=(4, 6),
                accumulation_tranches_pct=(1, 3, 5),
            )
        with self.assertRaisesRegex(ValueError, "accumulation levels must be strictly increasing"):
            SpotSignalConfig(accumulation_levels_pct=(6, 4, 8, 12))

class RollingSpotSignalMonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "runtime.sqlite3"
        bootstrap_runtime_db(self.db_path)

    def policy(self, asset: str, *, objective: str | None, minimum: float = 80) -> None:
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": asset,
                "quote_symbol": "USDT",
                "target_quantity": 100,
                "minimum_holding_pct": minimum,
                "trading_objective": objective,
            },
            path=self.db_path,
        )

    def monitor(self, client, *, execution_enabled: bool = True) -> RollingSpotSignalMonitor:
        return RollingSpotSignalMonitor(
            client,
            interval_seconds=300,
            execution_enabled=execution_enabled,
            logger=logging.getLogger("test.spot-signal"),
            db_path=self.db_path,
        )

    def test_monitor_uses_cash_objective_when_policy_does_not_specify_one(self):
        self.policy("NEAR", objective="accumulate_cash")
        self.policy("XRP", objective=None)
        client = FakeTickerClient(
            {
                "NEARUSDT": rolling_ticker(4, 4.4),
                "XRPUSDT": rolling_ticker(1, 0.9),
            }
        )

        results = self.monitor(client).refresh_once()
        near = load_spot_signal_snapshot("NEAR", path=self.db_path)
        xrp = load_spot_signal_snapshot("XRP", path=self.db_path)

        self.assertEqual(len(results), 2)
        self.assertEqual(near["opportunity"], "sell")
        self.assertEqual(near["level"], 4)
        self.assertTrue(near["strategy_eligible"])
        self.assertEqual(near["eligibility_reason"], "eligible")
        self.assertEqual(xrp["opportunity"], "buy")
        self.assertEqual(xrp["trading_objective"], "accumulate_cash")
        self.assertTrue(xrp["strategy_eligible"])
        self.assertEqual(xrp["eligibility_reason"], "eligible")

    def test_display_rules_use_one_cached_request_and_failure_does_not_stop_signals(self):
        for asset in ("NEAR", "IO"):
            self.policy(asset, objective="accumulate_cash")
        client = FakeTickerClient({pair: rolling_ticker(4, 4.4) for pair in ("NEARUSDT", "IOUSDT")})
        monitor = self.monitor(client)
        monitor.refresh_once()
        for signal in monitor.refresh_once():
            self.assertEqual(signal["market_rules"]["filters"][0]["stepSize"], "0.01")
        self.assertEqual(client.rules_calls, 1)
        monitor._rules_refresh_at = 0
        with patch.object(client, "get_exchange_info", side_effect=RuntimeError("offline")):
            monitor.refresh_once()
        signals = monitor.refresh_once()
        self.assertEqual(len(signals), 2)
        self.assertTrue(all(s["status"] == "ok" and s["market_rules"] is None for s in signals))

    def test_monitor_orders_complete_signal_batch_before_execution(self):
        self.policy("NEAR", objective="accumulate_cash")
        self.policy("XRP", objective="accumulate_cash")
        client = FakeTickerClient(
            {
                "NEARUSDT": rolling_ticker(4, 4.4),
                "XRPUSDT": rolling_ticker(1, 0.9),
            }
        )
        handled: list[str] = []
        monitor = RollingSpotSignalMonitor(
            client,
            interval_seconds=300,
            execution_enabled=True,
            logger=logging.getLogger("test.spot-signal"),
            db_path=self.db_path,
            snapshot_handler=lambda signal: handled.append(signal["asset_symbol"]),
            snapshot_orderer=lambda signals: list(reversed(signals)),
        )

        results = monitor.refresh_once()

        self.assertEqual([item["asset_symbol"] for item in results], ["NEAR", "XRP"])
        self.assertEqual(handled, ["XRP", "NEAR"])

    def test_monitor_recovers_pending_orders_before_loading_new_signals(self):
        events = []
        monitor = RollingSpotSignalMonitor(
            FakeTickerClient({}),
            interval_seconds=300,
            execution_enabled=True,
            logger=logging.getLogger("test.spot-signal"),
            db_path=self.db_path,
            pending_recovery_handler=lambda: events.append("recovered"),
        )

        self.assertEqual(monitor.refresh_once(), [])
        self.assertEqual(events, ["recovered"])

    def test_fully_protected_policy_is_not_strategy_eligible(self):
        self.policy("NEAR", objective="accumulate_asset", minimum=100)
        client = FakeTickerClient({"NEARUSDT": rolling_ticker(4, 4.8)})

        self.monitor(client).refresh_once()
        snapshot = load_spot_signal_snapshot("NEAR", path=self.db_path)

        self.assertEqual(snapshot["opportunity"], "sell")
        self.assertFalse(snapshot["strategy_eligible"])
        self.assertEqual(snapshot["eligibility_reason"], "fully_protected")

    def test_disabled_monitor_does_not_call_binance(self):
        self.policy("NEAR", objective="accumulate_cash")
        client = FakeTickerClient({"NEARUSDT": rolling_ticker(4, 4.4)})

        results = self.monitor(client, execution_enabled=False).refresh_once()

        self.assertEqual(results, [])
        self.assertEqual(client.calls, [])
        self.assertIsNone(load_spot_signal_snapshot("NEAR", path=self.db_path))

    def test_market_error_preserves_last_signal_but_disables_eligibility(self):
        self.policy("NEAR", objective="accumulate_cash")
        client = FakeTickerClient({"NEARUSDT": rolling_ticker(4, 4.4)})
        monitor = self.monitor(client)
        monitor.refresh_once()

        with patch("bot.spot_signal.run_binance_with_retries", side_effect=RuntimeError("offline")):
            self.assertEqual(monitor.refresh_once(), [])
        snapshot = load_spot_signal_snapshot("NEAR", path=self.db_path)

        self.assertEqual(snapshot["status"], "error")
        self.assertEqual(snapshot["opportunity"], "sell")
        self.assertFalse(snapshot["strategy_eligible"])
        self.assertEqual(snapshot["eligibility_reason"], "signal_unavailable")
        self.assertEqual(snapshot["error"], "offline")

    def test_missing_daily_inputs_keep_base_tranche(self):
        self.policy("NEAR", objective="accumulate_cash")
        client = FakeTickerClient({"NEARUSDT": rolling_ticker(4, 4.4)})

        self.monitor(client).refresh_once()
        snapshot = load_spot_signal_snapshot("NEAR", path=self.db_path)

        self.assertEqual(snapshot["final_tranche_pct"], 40)
        self.assertNotIn("indicator_context", snapshot)
        self.assertNotIn("sizing_modifier", snapshot)
        self.assertEqual(client.calls, [{"symbol": "NEARUSDT"}])

    def test_sell_daily_sizing_persists_entire_ladder(self):
        self.policy("NEAR", objective="accumulate_cash")
        monitor = self.monitor(FakeTickerClient({"NEARUSDT": rolling_ticker(4, 4.4)}))
        monitor.daily.cache = {("NEARUSDT", 1): {"rv20": 5, "adx14": 27},
                               ("BTCUSDT", 1): {"distance": 16}}
        monitor.refresh_once()
        snapshot = load_spot_signal_snapshot("NEAR", path=self.db_path)
        self.assertEqual(snapshot["effect_multiplier"], 2)
        self.assertEqual(snapshot["base_tranches_pct"], [20, 40, 60, 80])
        self.assertEqual(snapshot["final_tranche_pct"], 80)
        self.assertEqual(snapshot["accumulation_tranches_pct"], [1, 3, 5, 10])

    def test_hold_keeps_zero_final_tranche(self):
        self.policy("NEAR", objective="accumulate_cash")
        client = FakeTickerClient({"NEARUSDT": rolling_ticker(4, 4.05)})

        self.monitor(client).refresh_once()
        snapshot = load_spot_signal_snapshot("NEAR", path=self.db_path)

        self.assertEqual(snapshot["opportunity"], "hold")
        self.assertEqual(snapshot["final_tranche_pct"], 0)


if __name__ == "__main__":
    unittest.main()
