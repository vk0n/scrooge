from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
import math
import tempfile
import unittest
from unittest.mock import patch

from backtest.spot_bargain_analysis import build_bargain_analysis
from backtest.spot_engine import SpotPortfolioBacktester
from backtest.spot_initial_goal import initial_goal
from core.spot_buyback import market_reading
from core.spot_indicators import daily_readings
from backtest.spot_market_data import (
    BinanceSpotHistoricalAdapter,
    SpotCandle,
    SpotHistoricalDataset,
)
from backtest.spot_reporting import (
    _asset_capital_performance,
    _accumulation_metrics,
    _bargain_cash_flow_metrics,
    _campaign_metrics,
    _cleanup_accounting_rows,
    _cleanup_accounting_summary,
    _waiter_cleanup_metrics,
    build_spot_backtest_report,
    write_spot_backtest_artifacts,
)
from backtest.spot_report_html import (
    _free_reserve,
    _retained_reserve,
    _spendable_reserve,
    apply_terminal_buyback_view,
    display_spot_report_title,
)
from backtest.spot_runner import _parser as spot_runner_parser
from backtest.spot_scenario import (
    SpotBacktestAsset,
    SpotBacktestExecutionConfig,
    SpotBacktestScenario,
    export_current_treasury_scenario,
    load_spot_backtest_scenario,
)
from bot.spot_strategy import ProgressiveSpotSwingExecutor
from core.spot_progression import ProgressiveSwingConfig, initialize_sell_campaign_capacity
from core.spot_execution_rules import (
    normalize_market_quantity,
    validate_sell_opening_round_trip,
)
from core.spot_signal import SpotSignalConfig, evaluate_rolling_24h_opportunity
from core.spot_strategy import plan_spot_strategy_action


HOUR_MS = 60 * 60 * 1000
SYMBOL_INFO = {
    "filters": [
        {
            "filterType": "MARKET_LOT_SIZE",
            "minQty": "0.000001",
            "maxQty": "100000000",
            "stepSize": "0.000001",
        },
        {
            "filterType": "LOT_SIZE",
            "minQty": "0.000001",
            "maxQty": "100000000",
            "stepSize": "0.000001",
        },
        {
            "filterType": "PRICE_FILTER",
            "minPrice": "0.000001",
            "maxPrice": "100000000",
            "tickSize": "0.000001",
        },
        {"filterType": "MIN_NOTIONAL", "minNotional": "0.01"},
    ]
}


def asset(
    symbol: str,
    *,
    quantity: float = 100,
    binance: float | None = None,
    cold: float = 0,
    target: float = 100,
    minimum: float = 80,
    objective: str | None = "accumulate_cash",
) -> SpotBacktestAsset:
    binance_quantity = quantity - cold if binance is None else binance
    return SpotBacktestAsset(
        symbol=symbol,
        quantity=quantity,
        entry_cost=100,
        binance_quantity=binance_quantity,
        cold_storage_quantity=cold,
        unassigned_quantity=quantity - binance_quantity - cold,
        target_holding=target,
        minimum_holding_pct=minimum,
        trading_objective=objective,
        symbol_info=SYMBOL_INFO,
    )


def scenario(
    assets: tuple[SpotBacktestAsset, ...],
    *,
    hours: int = 36,
    starting_usdt: float = 1000,
    fee_rate: float = 0,
    slippage_bps: float = 0,
    retention_pct: float = 0,
) -> SpotBacktestScenario:
    start = datetime(2026, 1, 10, tzinfo=UTC)
    return SpotBacktestScenario(
        name="synthetic",
        start=start,
        end=start + timedelta(hours=hours),
        interval="1h",
        warmup_candles=60,
        starting_usdt=starting_usdt,
        assets=assets,
        execution=SpotBacktestExecutionConfig(
            fee_rate=fee_rate,
            slippage_bps=slippage_bps,
            force_close_at_end=False,
        ),
        signal=SpotSignalConfig(levels_pct=(5, 8, 12, 18)),
        progression=ProgressiveSwingConfig(
            close_profit_pct=5,
            estimated_fee_rate=fee_rate,
        ),
        data_cache_dir=Path("/tmp/spot-data"),
        output_dir=Path("/tmp/spot-output"),
        free_cash_retention_pct=retention_pct,
    )


def dataset(
    config: SpotBacktestScenario,
    price_by_symbol,
    *,
    future_extremes: bool = False,
    unavailable_symbols: frozenset[str] = frozenset(),
) -> SpotHistoricalDataset:
    candle_map = {}
    unavailable_open_times: dict[str, frozenset[int]] = {}
    for item in config.assets:
        rows = []
        first_open = config.start - timedelta(hours=config.warmup_candles)
        count = config.warmup_candles + int((config.end - config.start).total_seconds() // 3600)
        for index in range(count):
            replay_index = index - config.warmup_candles
            price = float(price_by_symbol(item.symbol, replay_index))
            open_at = first_open + timedelta(hours=index)
            open_ms = int(open_at.timestamp() * 1000)
            high = price * (10 if future_extremes and replay_index > 4 else 1.002)
            low = price * (0.1 if future_extremes and replay_index > 4 else 0.998)
            rows.append(
                SpotCandle(
                    open_time_ms=open_ms,
                    close_time_ms=open_ms + HOUR_MS - 1,
                    open=price,
                    high=high,
                    low=low,
                    close=price,
                    volume=100,
                )
            )
        candle_map[item.symbol] = tuple(rows)
        if item.symbol in unavailable_symbols:
            unavailable_open_times[item.symbol] = frozenset(
                row.open_time_ms for row in rows if row.open_time_ms >= int(config.start.timestamp() * 1000)
            )
    return SpotHistoricalDataset(
        candles=candle_map,
        symbol_info={item.symbol: SYMBOL_INFO for item in config.assets},
        interval="1h",
        interval_ms=HOUR_MS,
        source="synthetic",
        unavailable_open_times=unavailable_open_times,
    )


def minute_dataset(config: SpotBacktestScenario, price_by_symbol) -> SpotHistoricalDataset:
    interval_ms = 60 * 1000
    candle_map = {}
    for item in config.assets:
        rows = []
        first_open = config.start - timedelta(minutes=config.warmup_candles)
        replay_minutes = int((config.end - config.start).total_seconds() // 60)
        for index in range(config.warmup_candles + replay_minutes):
            replay_index = index - config.warmup_candles
            price = float(price_by_symbol(item.symbol, replay_index))
            open_at = first_open + timedelta(minutes=index)
            open_ms = int(open_at.timestamp() * 1000)
            rows.append(
                SpotCandle(
                    open_time_ms=open_ms,
                    close_time_ms=open_ms + interval_ms - 1,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=100,
                )
            )
        candle_map[item.symbol] = tuple(rows)
    return SpotHistoricalDataset(
        candles=candle_map,
        symbol_info={item.symbol: SYMBOL_INFO for item in config.assets},
        interval="1m",
        interval_ms=interval_ms,
        source="synthetic-minute",
    )


class SpotBacktestFrameworkTests(unittest.TestCase):
    def test_initial_goal_boundaries_and_warmup(self):
        self.assertEqual([initial_goal("C", {"rv": v}, 5) for v in (0, 3.5, 9, None, math.nan)],
                         [3, 5.25, 10, 5, 5])
        self.assertEqual([initial_goal("D", {"rv_rank": v}, 5)
                          for v in (0, 19.9, 20, 40, 60, 80, 100, None, math.nan)],
                         [3, 3, 4, 5, 7, 10, 10, 5, 5])
        day = 24 * HOUR_MS
        bars = [[i*day, 100+i, 101+i, 99+i, 100+i, 0, (i+1)*day-1] for i in range(201)]
        data = daily_readings(bars, include_rv_rank=True)
        self.assertTrue(math.isnan(data[199]["rv_rank"]))
        self.assertEqual(data[200]["rv_rank"], daily_readings(bars[:200], include_rv_rank=True)[200]["rv_rank"])
        self.assertNotIn("rv_rank", daily_readings(bars)[200])

    def test_initial_goal_is_fixed_at_sell_and_changes_execution(self):
        config = scenario((asset("AAA"),), hours=48)
        data = dataset(config, lambda _, i: 100 if i < 0 else 110 if i < 24 else 103)
        day = int(config.start.timestamp()) // 86400
        data.daily_market["AAA"] = {
            d: dict(market_reading({"rv20": rv}, {}, d), rv_rank=rank)
            for d, rv, rank in [(day, 6, 90), (day+1, 1, 10), (day+2, 1, 10)]
        }
        control = SpotPortfolioBacktester(replace(config, initial_goal_policy="fixed"), data).run()
        self.assertEqual(control.swings[0]["status"], "closed")
        for policy, goal in [(None, 9), ("C", 9), ("D", 10)]:
            replay = SpotPortfolioBacktester(config, data, initial_goal_policy=policy).run()
            first = replay.swings[0]
            self.assertEqual(first["status"], "open")
            self.assertEqual(first["reference_state"]["buyback"]["initial"], goal)
            self.assertEqual(first["reference_state"]["initial_goal"], goal)

    def test_runner_exposes_cleanup_disabled_control(self):
        args = spot_runner_parser().parse_args(
            ["--config", "scenario.yaml", "--disable-cleanup"]
        )

        self.assertTrue(args.disable_cleanup)

    def run_scenario(self, config, prices, **dataset_kwargs):
        return SpotPortfolioBacktester(config, dataset(config, prices, **dataset_kwargs)).run()

    def test_replay_progress_reports_start_and_completion(self):
        config = scenario((asset("AAA"),))
        updates = []

        SpotPortfolioBacktester(
            config,
            dataset(config, lambda _symbol, _index: 100),
        ).run(progress=lambda completed, total: updates.append((completed, total)))

        self.assertEqual(updates[0][0], 0)
        self.assertGreater(updates[0][1], 0)
        self.assertEqual(updates[-1], (updates[0][1], updates[0][1]))

    def test_replay_reuses_unchanged_planner_decision_across_action_phases(self):
        config = scenario((asset("AAA"),))
        replay = SpotPortfolioBacktester(
            config,
            dataset(config, lambda _symbol, _index: 100),
        )

        with patch(
            "backtest.spot_engine.plan_spot_strategy_action",
            return_value=None,
        ) as planner:
            replay.run()

        replay_steps = int((config.end - config.start).total_seconds() // 3600)
        self.assertEqual(planner.call_count, replay_steps - 1)

    def test_signal_fills_at_next_candle_open(self):
        config = scenario((asset("AAA"),), hours=3)
        result = self.run_scenario(
            config,
            lambda _symbol, index: 100 if index < 0 else 110 if index == 0 else 120,
        )

        opening = next(
            item
            for item in result.executions
            if item["reason"].get("action_type") == "open" and item["side"] == "sell"
        )
        self.assertEqual(opening["price"], 120)
        self.assertEqual(
            opening["executed_at_ms"],
            int((config.start + timedelta(hours=1)).timestamp() * 1000),
        )

    def test_cleanup_report_separates_restored_and_unrestored_inventory_pnl(self):
        rows = _cleanup_accounting_rows(
            [
                {
                    "asset_symbol": "AAA",
                    "quote_symbol": "USDT",
                    "origin_side": "sell",
                    "close_reason": "deep_loss_cleanup",
                    "economics": {
                        "realized_cash_gain_quote": 40,
                        "realized_net_asset_change": -2,
                        "realized_pnl_quote": -200,
                        "terminal_residual_pnl_quote": -40,
                        "unrecovered_quantity": 2,
                    },
                    "executions": [
                        {
                            "side": "sell",
                            "quantity": 10,
                            "price": 100,
                            "quote_quantity": 1000,
                            "fee_amount": 0,
                            "fee_asset": "USDT",
                        },
                        {
                            "side": "buy",
                            "quantity": 8,
                            "price": 120,
                            "quote_quantity": 960,
                            "fee_amount": 0,
                            "fee_asset": "USDT",
                            "reason": {
                                "action_type": "close",
                                "close_reason": "deep_loss_cleanup",
                            },
                        }
                    ],
                },
                {
                    "asset_symbol": "BBB",
                    "quote_symbol": "USDT",
                    "origin_side": "sell",
                    "close_reason": "age_l3_cleanup",
                    "economics": {
                        "realized_cash_gain_quote": -50,
                        "realized_net_asset_change": 0,
                        "realized_pnl_quote": -50,
                        "terminal_residual_pnl_quote": 0,
                        "unrecovered_quantity": 0,
                    },
                    "executions": [
                        {
                            "side": "sell",
                            "quantity": 10,
                            "price": 10,
                            "quote_quantity": 100,
                            "fee_amount": 0,
                            "fee_asset": "USDT",
                        },
                        {
                            "side": "buy",
                            "quantity": 10,
                            "price": 15,
                            "quote_quantity": 150,
                            "fee_amount": 0,
                            "fee_asset": "USDT",
                            "reason": {
                                "action_type": "close",
                                "close_reason": "age_l3_cleanup",
                            },
                        }
                    ],
                },
            ]
        )
        accounting = _cleanup_accounting_summary(rows)

        self.assertEqual(accounting["cash_change_quote"], -10)
        self.assertEqual(accounting["cash_loss_quote"], -50)
        self.assertEqual(accounting["cash_gain_quote"], 40)
        self.assertEqual(accounting["asset_value_change_quote"], -240)
        self.assertEqual(accounting["asset_quantity_change_by_asset"], {"AAA": -2})
        self.assertEqual(accounting["committed_proceeds_quote"], 1100)
        self.assertEqual(accounting["repurchase_spend_quote"], 1110)
        self.assertEqual(accounting["repurchase_count"], 2)
        self.assertEqual(accounting["average_repurchase_spend_quote"], 555)
        self.assertEqual(accounting["median_repurchase_spend_quote"], 555)
        self.assertEqual(accounting["maximum_repurchase_spend_quote"], 960)
        self.assertEqual(accounting["net_reserve_deployed_quote"], 10)
        self.assertEqual(accounting["restored_inventory_pnl_quote"], -210)
        self.assertEqual(accounting["inventory_residual_pnl_quote"], -40)
        self.assertEqual(accounting["inventory_deficit_quantity_by_asset"], {"AAA": 2})
        self.assertEqual(accounting["inventory_deficit_market_value_quote"], 240)
        self.assertEqual(accounting["economic_pnl_quote"], -250)
        self.assertEqual(accounting["reconciliation_delta_quote"], 0)

    def test_cleanup_settlement_delta_is_distinct_from_pre_cleanup_mark(self):
        rows = _cleanup_accounting_rows(
            [
                {
                    "asset_symbol": "AAA",
                    "quote_symbol": "USDT",
                    "origin_side": "sell",
                    "close_reason": "deep_loss_cleanup",
                    "executions": [
                        {
                            "side": "sell",
                            "quantity": 10,
                            "price": 100,
                            "quote_quantity": 1000,
                            "fee_amount": 0,
                            "fee_asset": "USDT",
                        },
                        {
                            "side": "buy",
                            "quantity": 10,
                            "price": 110,
                            "quote_quantity": 1100,
                            "fee_amount": 5,
                            "fee_asset": "USDT",
                            "reason": {"close_reason": "deep_loss_cleanup"},
                        },
                    ],
                }
            ]
        )
        accounting = _cleanup_accounting_summary(rows)

        self.assertEqual(accounting["pre_cleanup_mark_to_market_pnl_quote"], -100)
        self.assertEqual(accounting["lifecycle_pnl_quote"], -105)
        self.assertEqual(accounting["cleanup_settlement_delta_quote"], -5)
        self.assertEqual(accounting["cleanup_turnover_quote"], 1100)

    def test_terminal_report_values_committed_cash_as_effective_inventory(self):
        report = {
            "portfolio": {
                "starting_treasury_value": 100,
                "final_treasury_value": 85,
                "hodl_final_treasury_value": 50,
                "hodl_return_pct": -50,
                "initial_invested_capital": 100,
                "relative_wealth": {},
            },
            "shared_usdt": {"ending_available": 20},
            "success_metrics": {},
            "per_asset": {
                "AAA": {
                    "market": {"ending_price": 5},
                    "final": {},
                    "benchmark": {"hodl_value": 50, "scrooge_asset_value": 50},
                    "asset_recovery": {"effective_final_quantity": 12},
                }
            },
        }

        normalized = apply_terminal_buyback_view(report)
        normalized_again = apply_terminal_buyback_view(normalized)

        self.assertIs(normalized_again, normalized)
        self.assertEqual(normalized["portfolio"]["final_treasury_value"], 80)
        self.assertEqual(normalized["portfolio"]["difference_vs_hodl"], 30)
        self.assertEqual(normalized["portfolio"]["final_allocation_pct"]["AAA"], 75)
        self.assertEqual(normalized["portfolio"]["final_allocation_pct"]["USDT"], 25)
        self.assertEqual(
            normalized["per_asset"]["AAA"]["benchmark"]["scrooge_asset_value"],
            60,
        )
        self.assertEqual(
            normalized["per_asset"]["AAA"]["benchmark"][
                "physical_scrooge_asset_value"
            ],
            50,
        )

    def test_per_candle_drawdown_captures_intrahour_trough(self):
        base = scenario((asset("AAA", objective=None),), hours=2, starting_usdt=0)
        config = replace(base, interval="1m", warmup_candles=24 * 60)
        replay = SpotPortfolioBacktester(
            config,
            minute_dataset(
                config,
                lambda _symbol, index: 50 if index == 30 else 100,
            ),
        )

        report = build_spot_backtest_report(replay.run())

        self.assertEqual(report["portfolio"]["maximum_treasury_drawdown_pct"], -50)
        self.assertEqual(report["portfolio"]["maximum_hodl_drawdown_pct"], -50)

    def test_per_candle_relative_drawdown_captures_intrahour_underperformance(self):
        base = scenario((asset("AAA", objective=None),), hours=2, starting_usdt=0)
        config = replace(base, interval="1m", warmup_candles=24 * 60)
        replay = SpotPortfolioBacktester(
            config,
            minute_dataset(
                config,
                lambda _symbol, index: 2 if index == 30 else 1,
            ),
        )
        replay.assets["AAA"].binance_quantity = 50
        replay.usdt = 50

        result = replay.run()
        report = build_spot_backtest_report(result)
        relative = report["portfolio"]["relative_wealth"]

        self.assertEqual(len(result.equity), 3)
        self.assertAlmostEqual(relative["minimum"], 0.75)
        self.assertAlmostEqual(relative["maximum"], 1.0)
        self.assertAlmostEqual(relative["terminal"], 1.0)
        self.assertAlmostEqual(relative["maximum_drawdown_pct"], -25.0)

    def test_repeated_capacity_blocks_are_one_unique_opportunity(self):
        config = scenario((asset("AAA", objective=None),), hours=2)
        result = self.run_scenario(config, lambda _symbol, _index: 100)
        result.actions = [
            {
                "timestamp_ms": timestamp,
                "asset_symbol": "AAA",
                "campaign_id": campaign_id,
                "signal_level": level,
                "action_type": "hold",
                "reason": {"hold_reason": "max_open_bargains_per_asset"},
            }
            for timestamp, campaign_id, level in (
                (1, "campaign-a", 2),
                (2, "campaign-a", 2),
                (3, "campaign-b", 1),
            )
        ]
        result.actions.append(
            {
                "timestamp_ms": 5,
                "asset_symbol": "AAA",
                "campaign_id": "campaign-a",
                "signal_level": 2,
                "action_type": "hold",
                "reason": {"hold_reason": "capacity_cleanup_marked"},
            }
        )
        result.actions.append(
            {
                "timestamp_ms": 4,
                "asset_symbol": "AAA",
                "action_type": "close",
                "reason": {
                    "close_reason": "capacity_cleanup",
                    "capacity_saturated": True,
                    "capacity_pressure": False,
                },
            }
        )

        capacity = _waiter_cleanup_metrics(result)["capacity"]

        self.assertEqual(capacity["capacity_blocked_evaluations"], 4)
        self.assertEqual(capacity["capacity_blocked_cycles"], 4)
        self.assertEqual(capacity["unique_capacity_blocked_opportunities"], 2)
        self.assertEqual(capacity["capacity_cleanup_marks"], 1)
        self.assertEqual(capacity["capacity_cleanup_actions"], 1)
        self.assertEqual(capacity["cleanup_actions_while_capacity_saturated"], 1)

    def test_zero_capacity_campaign_does_not_distort_executable_utilization(self):
        config = scenario((asset("AAA", objective=None),), hours=2)
        result = self.run_scenario(config, lambda _symbol, _index: 100)
        zero_capacity = initialize_sell_campaign_capacity(
            {"active_side": "sell", "campaign_id": "at-policy-floor"},
            {
                "target_quantity": 1000,
                "minimum_holding_pct": 20,
                "policy_sellable_quantity": 0,
            },
        )
        result.sell_campaigns = [
            {**zero_capacity, "asset_symbol": "AAA", "highest_completed_level": 0},
            {
                "campaign_id": "executable",
                "asset_symbol": "AAA",
                "campaign_capacity_quantity": 100,
                "campaign_consumed_quantity": 50,
                "campaign_capacity_mode": "normal",
                "highest_completed_level": 2,
            },
        ]

        metrics = _campaign_metrics(result)

        self.assertEqual(metrics["total_signal_sell_campaigns"], 2)
        self.assertEqual(metrics["executable_sell_campaigns"], 1)
        self.assertEqual(metrics["zero_capacity_sell_campaigns"], 1)
        self.assertEqual(metrics["normal_executable_campaigns"], 1)
        self.assertEqual(metrics["full_deploy_executable_campaigns"], 0)
        self.assertEqual(metrics["average_utilization_pct"], 50)
        self.assertEqual(metrics["median_utilization_pct"], 50)

    def test_backtest_cold_storage_limits_campaign_to_binance_custody(self):
        config = scenario(
            (
                asset(
                    "AAA",
                    quantity=1000,
                    binance=300,
                    cold=700,
                    target=1000,
                    minimum=20,
                ),
            ),
            hours=2,
        )
        replay = SpotPortfolioBacktester(
            config,
            dataset(config, lambda _symbol, _index: 100),
        )

        holding = replay.assets["AAA"].holding(100)
        campaign = initialize_sell_campaign_capacity(
            {"active_side": "sell", "campaign_id": "cold-storage"},
            holding,
        )

        self.assertEqual(holding["policy_sellable_quantity"], 800)
        self.assertEqual(holding["custody_sellable_quantity"], 300)
        self.assertEqual(holding["immediately_sellable_quantity"], 300)
        self.assertEqual(campaign["campaign_capacity_quantity"], 150)

    def test_asset_recovery_exposes_weighted_physical_and_effective_inventory(self):
        config = scenario(
            (asset("HEAVY", objective=None), asset("LIGHT", objective=None)),
            hours=2,
            starting_usdt=0,
        )
        result = self.run_scenario(
            config,
            lambda symbol, _index: 100 if symbol == "HEAVY" else 10,
        )
        result.assets["HEAVY"].binance_quantity = 50

        recovery = build_spot_backtest_report(result)["success_metrics"]["asset_recovery"]

        self.assertEqual(recovery["average_actual_quantity_pct"], 75)
        self.assertAlmostEqual(recovery["weighted_actual_quantity_pct"], 54.5454545)
        self.assertAlmostEqual(recovery["weighted_effective_quantity_pct"], 54.5454545)

    def test_live_and_backtest_reference_the_same_decision_function(self):
        self.assertIs(
            ProgressiveSpotSwingExecutor.handle_signal.__globals__["plan_spot_strategy_action"],
            plan_spot_strategy_action,
        )

    def test_untradeable_dust_does_not_starve_other_backtest_closes(self):
        config = scenario((asset("AAA"),))
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 90))
        replay.dataset.symbol_info["AAA"] = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.01",
                    "maxQty": "100000000",
                    "stepSize": "0.01",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "0.01"},
            ]
        }
        opened_at_ms = int(config.start.timestamp() * 1000)
        for swing_id, opening_price, quantity in (
            ("dust", 120, 0.001),
            ("tradable", 110, 10),
        ):
            replay.swings[swing_id] = {
                "swing_id": swing_id,
                "asset_symbol": "AAA",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "status": "open",
                "source": "strategy",
                "opened_at_ms": opened_at_ms,
                "executions": [
                    {
                        "execution_id": f"open-{swing_id}",
                        "side": "sell",
                        "quantity": quantity,
                        "price": opening_price,
                        "quote_quantity": quantity * opening_price,
                        "fee_amount": 0,
                        "fee_asset": "USDT",
                    }
                ],
            }

        decision = replay._plan_executable_action(
            "AAA",
            signal={
                "opportunity": "hold",
                "level": 0,
                "strategy_eligible": True,
                "current_price": 90,
                "current_at_ms": opened_at_ms,
                "evaluated_at_ms": opened_at_ms,
            },
            campaign={},
            observed_price=90,
            available_quote=1000,
            available_accumulation_quote=1000,
            timestamp_ms=opened_at_ms,
        )

        self.assertEqual(decision["swing_id"], "tradable")
        self.assertEqual(replay.permanently_blocked_close_swings, {"dust"})
        self.assertEqual(len(replay.rejections), 1)

    def test_quantity_normalization_snaps_float_noise_to_exact_step(self):
        quantity, _ = normalize_market_quantity(
            {
                "filters": [
                    {
                        "filterType": "MARKET_LOT_SIZE",
                        "minQty": "0.01",
                        "maxQty": "100000000",
                        "stepSize": "0.01",
                    }
                ]
            },
            261.17999999999995,
        )

        self.assertEqual(str(quantity), "261.18")

    def test_sell_opening_must_remain_closable_at_profit_target(self):
        symbol_info = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.01",
                    "maxQty": "100000000",
                    "stepSize": "0.01",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
            ]
        }
        quantity, _ = normalize_market_quantity(symbol_info, 5.1)

        with self.assertRaisesRegex(ValueError, "too small to remain closable"):
            validate_sell_opening_round_trip(
                symbol_info,
                quantity=quantity,
                price=1,
                trading_objective="accumulate_cash",
                close_profit_pct=5,
                estimated_fee_rate=0.001,
            )

        quantity, _ = normalize_market_quantity(symbol_info, 5.3)
        validate_sell_opening_round_trip(
            symbol_info,
            quantity=quantity,
            price=1,
            trading_objective="accumulate_cash",
            close_profit_pct=5,
            estimated_fee_rate=0.001,
        )

    def test_asset_accumulation_opening_reserves_room_for_both_fees(self):
        symbol_info = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.001",
                    "maxQty": "100000000",
                    "stepSize": "0.001",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
            ]
        }
        quantity, _ = normalize_market_quantity(symbol_info, 5.005)

        with self.assertRaisesRegex(ValueError, "too small to remain closable"):
            validate_sell_opening_round_trip(
                symbol_info,
                quantity=quantity,
                price=1,
                trading_objective="accumulate_asset",
                close_profit_pct=5,
                estimated_fee_rate=0.001,
            )

        quantity, _ = normalize_market_quantity(symbol_info, 5.02)
        validate_sell_opening_round_trip(
            symbol_info,
            quantity=quantity,
            price=1,
            trading_objective="accumulate_asset",
            close_profit_pct=5,
            estimated_fee_rate=0.001,
        )

    def test_atomic_close_allows_a_normalized_quantity_that_leaves_dust(self):
        config = scenario((asset("AAA"),), starting_usdt=100)
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 1.4))
        replay.dataset.symbol_info["AAA"] = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.1",
                    "maxQty": "100000000",
                    "stepSize": "0.1",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
            ]
        }
        replay.swings["close-without-dust"] = {
            "swing_id": "close-without-dust",
            "asset_symbol": "AAA",
            "quote_symbol": "USDT",
            "origin_side": "sell",
            "trading_objective": "accumulate_cash",
            "status": "open",
            "source": "strategy",
            "opened_at_ms": replay.start_ms,
            "executions": [
                {
                    "execution_id": "opening",
                    "side": "sell",
                    "quantity": 5,
                    "price": 1.5,
                    "quote_quantity": 7.5,
                    "fee_amount": 0,
                    "fee_asset": "USDT",
                }
            ],
        }

        error, permanent = replay._close_preflight_error(
            "AAA",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": "close-without-dust",
                "requested_quantity": 4.8,
                "reason": {"quantity_basis": "available_quote"},
            },
            observed_price=1.4,
            available_quote=100,
        )

        self.assertIsNone(error)
        self.assertFalse(permanent)

    def test_cash_limited_asset_accumulation_close_is_rechecked_later(self):
        config = scenario((asset("AAA", objective="accumulate_asset"),))
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 90))
        replay.dataset.symbol_info["AAA"] = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.01",
                    "maxQty": "100000000",
                    "stepSize": "0.01",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "0.01"},
            ]
        }
        error, permanent = replay._close_preflight_error(
            "AAA",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": "cash-limited",
                "requested_quantity": 0.001,
                "reason": {"quantity_basis": "reusable_quote"},
            },
            observed_price=90,
            available_quote=0.09,
        )

        self.assertIn("rounds to zero", error)
        self.assertFalse(permanent)

    def test_execution_time_cash_shortage_does_not_permanently_block_close(self):
        config = scenario((asset("AAA"),), starting_usdt=0)
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 90))
        replay._execute_action(
            "AAA",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": "retry-when-cash-returns",
                "requested_quantity": 10,
                "reason": {"quantity_basis": "remaining_asset"},
            },
            observed_price=90,
            timestamp_ms=int(config.start.timestamp() * 1000),
        )

        self.assertNotIn("retry-when-cash-returns", replay.permanently_blocked_close_swings)
        self.assertEqual(replay.rejections[0]["swing_id"], "retry-when-cash-returns")
        self.assertEqual(replay.executions, [])

    def test_signal_batches_with_closes_run_before_new_openings_across_assets(self):
        config = scenario((asset("EARLY", minimum=0), asset("LATE", minimum=0)))
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 90))
        for symbol, swing_id, side, price in (
            ("EARLY", "early-close", "buy", 80),
            ("LATE", "late-close", "sell", 100),
        ):
            replay.swings[swing_id] = {
                "swing_id": swing_id,
                "asset_symbol": symbol,
                "quote_symbol": "USDT",
                "origin_side": side,
                "trading_objective": "accumulate_cash",
                "status": "open",
                "source": "strategy",
                "opened_at_ms": replay.start_ms,
                "executions": [
                    {
                        "execution_id": f"{swing_id}-open",
                        "side": side,
                        "quantity": 1,
                        "price": price,
                        "quote_quantity": price,
                        "fee_amount": 0,
                        "fee_asset": "USDT",
                    }
                ],
            }
        replay.assets["LATE"].binance_quantity -= 1
        replay.usdt += 100
        candles = {
            symbol: next(row for row in replay.dataset.candles[symbol] if row.open_time_ms == replay.start_ms)
            for symbol in ("EARLY", "LATE")
        }
        sell_signal = {
            "opportunity": "sell",
            "level": 1,
            "strategy_eligible": True,
            "eligibility_reason": "eligible",
            "trading_objective": "accumulate_cash",
            "current_price": 90,
            "rolling_change_pct": 10,
            "evaluated_at_ms": candles["EARLY"].close_time_ms,
            "base_tranche_pct": 10,
            "accumulation_tranche_pct": 1,
            "base_tranches_pct": [10, 20, 30, 40],
            "accumulation_tranches_pct": [1, 3, 5, 10],
            "final_tranche_pct": 10,
        }
        hold_signal = {
            **sell_signal,
            "opportunity": "hold",
            "level": 0,
            "base_tranche_pct": 0,
        }
        signals = {"EARLY": sell_signal, "LATE": hold_signal}

        with patch.object(
            replay,
            "_signal_for",
            side_effect=lambda symbol, _candle, reference=None: signals[symbol],
        ):
            replay._evaluate_cycle(candles, references=candles)

        self.assertEqual(
            [
                (action["asset_symbol"], action["action_type"])
                for action in replay.actions
            ],
            [("EARLY", "close"), ("LATE", "close"), ("EARLY", "open")],
        )

    def test_backtest_executes_all_eligible_asset_actions_in_one_signal_batch(self):
        config = scenario((asset("AAA", minimum=0),), starting_usdt=1000)
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 90))
        replay.assets["AAA"].binance_quantity -= 2
        replay.usdt += 220
        for index, opening_price in enumerate((100, 120), start=1):
            swing_id = f"profit-{index}"
            replay.swings[swing_id] = {
                "swing_id": swing_id,
                "asset_symbol": "AAA",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "status": "open",
                "source": "strategy",
                "opened_at_ms": replay.start_ms - index,
                "executions": [
                    {
                        "execution_id": f"open-{index}",
                        "side": "sell",
                        "quantity": 1,
                        "price": opening_price,
                        "quote_quantity": opening_price,
                        "fee_amount": 0,
                        "fee_asset": "USDT",
                    }
                ],
            }
        candle = next(
            row for row in replay.dataset.candles["AAA"] if row.open_time_ms == replay.start_ms
        )
        signal = {
            "opportunity": "sell",
            "level": 1,
            "strategy_eligible": True,
            "trading_objective": "accumulate_cash",
            "current_price": 90,
            "evaluated_at_ms": candle.close_time_ms,
            "base_tranche_pct": 10,
            "final_tranche_pct": 10,
        }
        campaign = initialize_sell_campaign_capacity(
            {"campaign_id": "sell-campaign", "active_side": "sell", "highest_completed_level": 0},
            replay.assets["AAA"].holding(90),
            config=config.progression,
        )
        replay.campaigns["AAA"] = campaign

        replay._execute_signal_batch("AAA", candle, signal, campaign)

        self.assertEqual([action["action_type"] for action in replay.actions], ["close", "close", "open"])
        self.assertEqual(len({action["timestamp_ms"] for action in replay.actions}), 1)
        self.assertTrue(all(replay.swings[swing_id]["status"] == "closed" for swing_id in ("profit-1", "profit-2")))

    def test_backtest_sell_level_requires_better_execution_price(self):
        config = scenario((asset("AAA", minimum=0),), starting_usdt=1000)
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 100))
        campaign = initialize_sell_campaign_capacity(
            {
                "campaign_id": "sell-price-guard",
                "active_side": "sell",
                "highest_completed_level": 1,
                "last_opening_price": 100,
            },
            replay.assets["AAA"].holding(100),
            config=config.progression,
        )
        campaign["campaign_consumed_quantity"] = 5
        replay.campaigns["AAA"] = campaign
        replay.sell_campaigns.append(campaign)
        action = {
            "action_key": "open:sell-price-guard:level:2",
            "action_type": "open",
            "side": "sell",
            "swing_id": "guarded-l2",
            "campaign_id": "sell-price-guard",
            "requested_quantity": 10,
            "signal": {"level": 2, "current_price": 101},
            "reason": {
                "action_type": "open",
                "minimum_opening_price_exclusive": 100,
            },
            "decided_at_ms": replay.start_ms,
        }

        rejected = replay._execute_action(
            "AAA",
            action,
            observed_price=99,
            timestamp_ms=replay.start_ms,
        )
        completed = replay._execute_action(
            "AAA",
            action,
            observed_price=101,
            timestamp_ms=replay.start_ms + 1,
        )

        self.assertFalse(rejected)
        self.assertTrue(completed)
        self.assertEqual(replay.campaigns["AAA"]["highest_completed_level"], 2)
        self.assertEqual(replay.campaigns["AAA"]["last_opening_price"], 101)
        self.assertEqual(len(replay.executions), 1)

    def test_backtest_accumulation_level_requires_better_execution_price(self):
        config = scenario(
            (asset("AAA", minimum=0, objective="accumulate_asset"),),
            starting_usdt=1000,
        )
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 100))
        replay.campaigns["AAA"] = {
            "campaign_id": "buy-price-guard",
            "active_side": "buy",
            "highest_completed_level": 1,
            "last_opening_price": 100,
        }
        action = {
            "action_key": "accumulate_asset:buy-price-guard:level:2",
            "action_type": "accumulate_asset",
            "side": "buy",
            "swing_id": None,
            "campaign_id": "buy-price-guard",
            "requested_quantity": 0.1,
            "signal": {"level": 2, "current_price": 99},
            "reason": {
                "action_type": "accumulate_asset",
                "maximum_opening_price_exclusive": 100,
            },
            "decided_at_ms": replay.start_ms,
        }

        rejected = replay._execute_action(
            "AAA",
            action,
            observed_price=101,
            timestamp_ms=replay.start_ms,
        )
        completed = replay._execute_action(
            "AAA",
            action,
            observed_price=99,
            timestamp_ms=replay.start_ms + 1,
        )

        self.assertFalse(rejected)
        self.assertTrue(completed)
        self.assertEqual(replay.campaigns["AAA"]["highest_completed_level"], 1)
        self.assertEqual(
            replay.campaigns["AAA"]["accumulation_highest_completed_level"],
            2,
        )
        self.assertEqual(replay.campaigns["AAA"]["last_accumulation_opening_price"], 99)
        self.assertEqual(len(replay.accumulations), 1)

    def test_report_title_uses_replay_period_instead_of_market_migration_details(self):
        legacy_name = "treasury-10-assets-real-quantities-6m-ton-to-gram"

        self.assertEqual(
            display_spot_report_title(
                legacy_name,
                "2026-03-25T00:00:00+00:00",
                "2026-09-24T00:00:00+00:00",
            ),
            "Scrooge Treasury: Six-Month Portfolio Replay",
        )
        self.assertEqual(
            display_spot_report_title(
                legacy_name,
                "2025-09-24T00:00:00+00:00",
                "2026-09-24T00:00:00+00:00",
            ),
            "Scrooge Treasury: One-Year Portfolio Replay",
        )

    def test_repeated_run_is_deterministic(self):
        config = scenario((asset("AAA"),))
        prices = lambda _symbol, index: 111 if 0 <= index < 3 else 100

        first = self.run_scenario(config, prices)
        second = self.run_scenario(config, prices)

        self.assertEqual(first.equity, second.equity)
        self.assertEqual(first.actions, second.actions)
        self.assertEqual(first.swings, second.swings)

    def test_bargain_analysis_preserves_partial_pnl_and_external_fees(self):
        swings = [
            {
                "swing_id": "closed",
                "asset_symbol": "AAA",
                "status": "closed",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "quote_symbol": "USDT",
                "age_seconds": 48 * 3600,
                "strategy_reason": {"signal_level": 2},
                "executions": [{}, {}],
                "economics": {
                    "opening_quote_quantity": 100,
                    "realized_pnl_quote": 10,
                    "unrealized_pnl_quote": 0,
                    "fees_by_asset": {"USDT": 1},
                },
            },
            {
                "swing_id": "partial",
                "asset_symbol": "AAA",
                "status": "partially_closed",
                "origin_side": "buy",
                "trading_objective": "accumulate_asset",
                "quote_symbol": "USDT",
                "age_seconds": 10 * 86400,
                "strategy_reason": {"signal_level": 1},
                "executions": [{}],
                "economics": {
                    "opening_quote_quantity": 50,
                    "realized_pnl_quote": 2,
                    "unrealized_pnl_quote": -3,
                    "fees_by_asset": {"BNB": 0.01},
                },
            },
        ]

        analysis = build_bargain_analysis(swings)

        self.assertEqual(analysis["overview"]["closed"], 1)
        self.assertEqual(analysis["overview"]["partially_closed"], 1)
        self.assertEqual(analysis["overview"]["realized_pnl_quote"], 12)
        self.assertEqual(analysis["overview"]["unrealized_pnl_quote"], -3)
        self.assertEqual(analysis["overview"]["net_pnl_quote"], 9)
        self.assertEqual(analysis["overview"]["quote_fees"], 1)
        self.assertEqual(analysis["overview"]["fees_by_asset"]["BNB"], 0.01)
        self.assertEqual(analysis["risk"]["underwater_open_count"], 1)
        self.assertEqual(len(analysis["breakdowns"]["signal_level"]), 2)

    def test_warmup_signals_cannot_trade(self):
        config = scenario((asset("AAA"),), hours=8)
        prices = lambda _symbol, index: 130 if index < -24 else 100

        result = self.run_scenario(config, prices)

        self.assertEqual(result.actions, [])
        self.assertEqual(result.swings, [])

    def test_declared_market_migration_gap_cannot_signal_or_trade(self):
        config = scenario((asset("AAA"),), hours=8)
        historical = dataset(
            config,
            lambda _symbol, index: 110 if index >= 0 else 100,
            unavailable_symbols=frozenset({"AAA"}),
        )

        result = SpotPortfolioBacktester(config, historical).run()

        self.assertEqual(result.signals, [])
        self.assertEqual(result.actions, [])
        self.assertEqual(result.swings, [])

    def test_partial_candle_cache_downloads_and_persists_missing_tail(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        end = start + timedelta(hours=3)
        start_ms = int(start.timestamp() * 1000)

        def candle(index: int) -> SpotCandle:
            open_ms = start_ms + index * HOUR_MS
            return SpotCandle(
                open_time_ms=open_ms,
                close_time_ms=open_ms + HOUR_MS - 1,
                open=100 + index,
                high=101 + index,
                low=99 + index,
                close=100 + index,
                volume=10,
            )

        with tempfile.TemporaryDirectory() as tmp:
            adapter = BinanceSpotHistoricalAdapter(tmp)
            cache_path = Path(tmp) / "klines" / f"AAAUSDT-1h-{start_ms}-{int(end.timestamp() * 1000)}.csv"
            cache_path.parent.mkdir(parents=True)
            adapter._write_candles(cache_path, [candle(0), candle(1)])

            with patch.object(adapter, "_download_candles", return_value=[candle(2)]) as download:
                rows, source = adapter.load_candles(
                    "AAAUSDT",
                    interval="1h",
                    start=start,
                    end=end,
                )

            self.assertEqual([row.open_time_ms for row in rows], [candle(i).open_time_ms for i in range(3)])
            self.assertEqual(source, "binance_spot_rest")
            self.assertEqual(len(adapter._read_candles(cache_path)), 3)
            download.assert_called_once_with(
                "AAAUSDT",
                interval="1h",
                start_ms=candle(2).open_time_ms,
                end_ms=int(end.timestamp() * 1000),
            )

    def test_covering_candle_cache_is_reused_without_network(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        start_ms = int(start.timestamp() * 1000)

        def candle(index: int) -> SpotCandle:
            open_ms = start_ms + index * HOUR_MS
            return SpotCandle(
                open_time_ms=open_ms,
                close_time_ms=open_ms + HOUR_MS - 1,
                open=100 + index,
                high=101 + index,
                low=99 + index,
                close=100 + index,
                volume=10,
            )

        with tempfile.TemporaryDirectory() as tmp:
            adapter = BinanceSpotHistoricalAdapter(tmp)
            cache_path = (
                Path(tmp)
                / "klines"
                / f"AAAUSDT-1h-{start_ms}-{start_ms + 5 * HOUR_MS}.csv"
            )
            cache_path.parent.mkdir(parents=True)
            adapter._write_candles(cache_path, [candle(index) for index in range(5)])

            with patch.object(adapter, "_download_candles") as download:
                rows, source = adapter.load_candles(
                    "AAAUSDT",
                    interval="1h",
                    start=start + timedelta(hours=1),
                    end=start + timedelta(hours=4),
                )

        self.assertEqual(source, "cache")
        self.assertEqual(
            [row.open_time_ms for row in rows],
            [candle(index).open_time_ms for index in range(1, 4)],
        )
        download.assert_not_called()

    def test_overlapping_candle_cache_downloads_only_missing_prefix(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        start_ms = int(start.timestamp() * 1000)

        def candle(index: int) -> SpotCandle:
            open_ms = start_ms + index * HOUR_MS
            return SpotCandle(
                open_time_ms=open_ms,
                close_time_ms=open_ms + HOUR_MS - 1,
                open=100 + index,
                high=101 + index,
                low=99 + index,
                close=100 + index,
                volume=10,
            )

        with tempfile.TemporaryDirectory() as tmp:
            adapter = BinanceSpotHistoricalAdapter(tmp)
            overlapping = (
                Path(tmp)
                / "klines"
                / f"AAAUSDT-1h-{start_ms + 2 * HOUR_MS}-{start_ms + 5 * HOUR_MS}.csv"
            )
            overlapping.parent.mkdir(parents=True)
            adapter._write_candles(overlapping, [candle(index) for index in range(2, 5)])

            with patch.object(
                adapter,
                "_download_candles",
                return_value=[candle(0), candle(1)],
            ) as download:
                rows, source = adapter.load_candles(
                    "AAAUSDT",
                    interval="1h",
                    start=start,
                    end=start + timedelta(hours=5),
                )

        self.assertEqual(source, "binance_spot_rest")
        self.assertEqual([row.open_time_ms for row in rows], [candle(i).open_time_ms for i in range(5)])
        download.assert_called_once_with(
            "AAAUSDT",
            interval="1h",
            start_ms=start_ms,
            end_ms=start_ms + 2 * HOUR_MS,
        )

    def test_market_wide_candle_gap_is_flat_filled_and_marked_unavailable(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        start_ms = int(start.timestamp() * 1000)

        def row(index: int, price: float) -> SpotCandle:
            open_ms = start_ms + index * HOUR_MS
            return SpotCandle(
                open_time_ms=open_ms,
                close_time_ms=open_ms + HOUR_MS - 1,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=10,
            )

        assets = [
            {
                "symbol": symbol,
                "candles": [row(0, price), row(1, price), row(4, price + 1), row(5, price + 1)],
                "symbol_info": {"symbol": f"{symbol}USDT"},
                "source": "cache",
                "unavailable": frozenset(),
            }
            for symbol, price in (("AAA", 100), ("BBB", 200))
        ]

        repaired = BinanceSpotHistoricalAdapter._repair_common_market_gaps(
            assets,
            interval_ms=HOUR_MS,
            start=start,
            end=start + timedelta(hours=6),
        )

        for item, price in zip(repaired, (100, 200)):
            self.assertEqual(len(item["candles"]), 6)
            self.assertEqual(item["candles"][2].close, price)
            self.assertEqual(item["candles"][3].volume, 0)
            self.assertEqual(
                item["unavailable"],
                frozenset({start_ms + 2 * HOUR_MS, start_ms + 3 * HOUR_MS}),
            )

    def test_prelisting_warmup_gap_is_flat_filled_and_marked_unavailable(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        start_ms = int(start.timestamp() * 1000)

        def row(index: int, price: float) -> SpotCandle:
            open_ms = start_ms + index * HOUR_MS
            return SpotCandle(
                open_time_ms=open_ms,
                close_time_ms=open_ms + HOUR_MS - 1,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=10,
            )

        assets = [
            {
                "symbol": "AAA",
                "candles": [row(index, 100) for index in range(6)],
                "symbol_info": {"symbol": "AAAUSDT"},
                "source": "cache",
                "unavailable": frozenset(),
            },
            {
                "symbol": "NEW",
                "candles": [row(index, 25) for index in range(2, 6)],
                "symbol_info": {"symbol": "NEWUSDT"},
                "source": "cache",
                "unavailable": frozenset(),
            },
        ]

        repaired = BinanceSpotHistoricalAdapter._repair_common_market_gaps(
            assets,
            interval_ms=HOUR_MS,
            start=start,
            replay_start=start + timedelta(hours=3),
            end=start + timedelta(hours=6),
        )

        new_asset = repaired[1]
        self.assertEqual(len(new_asset["candles"]), 6)
        self.assertEqual([row.close for row in new_asset["candles"][:2]], [25, 25])
        self.assertEqual(
            new_asset["unavailable"],
            frozenset({start_ms, start_ms + HOUR_MS}),
        )

    def test_asset_specific_candle_gap_still_aborts_replay(self):
        start = datetime(2026, 1, 1, tzinfo=UTC)
        start_ms = int(start.timestamp() * 1000)

        def row(index: int) -> SpotCandle:
            open_ms = start_ms + index * HOUR_MS
            return SpotCandle(
                open_time_ms=open_ms,
                close_time_ms=open_ms + HOUR_MS - 1,
                open=100,
                high=100,
                low=100,
                close=100,
                volume=10,
            )

        assets = [
            {
                "symbol": "AAA",
                "candles": [row(0), row(1), row(4), row(5)],
                "symbol_info": {"symbol": "AAAUSDT"},
                "source": "cache",
                "unavailable": frozenset(),
            },
            {
                "symbol": "BBB",
                "candles": [row(index) for index in range(6)],
                "symbol_info": {"symbol": "BBBUSDT"},
                "source": "cache",
                "unavailable": frozenset(),
            },
        ]

        with self.assertRaisesRegex(ValueError, "not market-wide"):
            BinanceSpotHistoricalAdapter._repair_common_market_gaps(
                assets,
                interval_ms=HOUR_MS,
                start=start,
                end=start + timedelta(hours=6),
            )

    def test_future_candle_extremes_do_not_change_decisions(self):
        config = scenario((asset("AAA"),))
        prices = lambda _symbol, index: 111 if 0 <= index < 3 else 100

        normal = self.run_scenario(config, prices)
        extreme = self.run_scenario(config, prices, future_extremes=True)

        self.assertEqual(normal.actions, extreme.actions)
        self.assertEqual(normal.equity, extreme.equity)

    def test_unavailable_rolling_reference_does_not_create_signal(self):
        config = scenario((asset("AAA"),))
        historical = dataset(config, lambda _symbol, index: 108 if index >= 0 else 100)
        replay_open_ms = int(config.start.timestamp() * 1000)
        unavailable_reference_ms = replay_open_ms - 24 * HOUR_MS
        historical = replace(
            historical,
            unavailable_open_times={"AAA": frozenset({unavailable_reference_ms})},
        )
        replay = SpotPortfolioBacktester(config, historical)

        signal = replay._signal_for("AAA", replay._replay_rows()["AAA"][0])

        self.assertIsNone(signal)

    def test_incomplete_historical_range_fails_instead_of_shortening_replay(self):
        config = scenario((asset("AAA"),), hours=6)
        historical = dataset(config, lambda _symbol, _index: 100)
        historical.candles["AAA"] = historical.candles["AAA"][:-1]

        with self.assertRaisesRegex(ValueError, "complete requested replay range"):
            SpotPortfolioBacktester(config, historical)

    def test_rolling_signal_is_the_live_domain_result(self):
        config = scenario((asset("AAA"),), hours=4)
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, index: 108 if index >= 0 else 100))
        candle = replay._replay_rows()["AAA"][0]

        actual = replay._signal_for("AAA", candle)
        expected = evaluate_rolling_24h_opportunity(
            current_price=108,
            reference_price=100,
            current_at_ms=candle.close_time_ms,
            reference_at_ms=candle.close_time_ms - 24 * HOUR_MS,
            config=config.signal,
        )

        self.assertEqual(actual["opportunity"], expected["opportunity"])
        self.assertEqual(actual["level"], expected["level"])
        self.assertEqual(actual["base_tranche_pct"], expected["base_tranche_pct"])

    def test_minute_replay_uses_fixed_signal_allocation_without_indicators(self):
        base = scenario((asset("AAA"),), hours=1)
        config = replace(
            base,
            interval="1m",
            warmup_candles=1440,
            end=base.start + timedelta(minutes=2),
        )
        first_open = config.start - timedelta(minutes=config.warmup_candles)
        rows = []
        for index in range(config.warmup_candles + 2):
            open_time_ms = int((first_open + timedelta(minutes=index)).timestamp() * 1000)
            price = 108.0 if index >= config.warmup_candles else 100.0
            rows.append(
                SpotCandle(
                    open_time_ms=open_time_ms,
                    close_time_ms=open_time_ms + 60_000 - 1,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=1,
                )
            )
        historical = SpotHistoricalDataset(
            candles={"AAA": tuple(rows)},
            symbol_info={"AAA": SYMBOL_INFO},
            interval="1m",
            interval_ms=60_000,
            source="synthetic",
        )
        replay = SpotPortfolioBacktester(config, historical)

        signal = replay._signal_for("AAA", replay._replay_rows()["AAA"][0])

        self.assertEqual(signal["opportunity"], "sell")
        self.assertEqual(signal["final_tranche_pct"], signal["base_tranche_pct"])
        self.assertNotIn("indicator_context", signal)
        self.assertNotIn("sizing_modifier", signal)

    def test_buy_signal_does_not_open_buy_origin_bargains(self):
        config = scenario(
            (asset("BBB", quantity=10, target=10), asset("AAA", quantity=10, target=10)),
            hours=6,
            starting_usdt=100,
        )
        result = self.run_scenario(config, lambda _symbol, index: 90 if index >= 0 else 100)

        self.assertEqual(config.asset_order, ("AAA", "BBB"))
        self.assertTrue(result.actions)
        self.assertTrue(all(item["action_type"] == "campaign_only" for item in result.actions))
        self.assertEqual(result.swings, [])
        self.assertEqual(result.executions, [])
        self.assertEqual(result.final_usdt, 100)

    def test_asset_buy_accumulates_from_diminishing_shared_free_reserve(self):
        config = scenario(
            (
                asset("BBB", quantity=10, target=10, objective="accumulate_asset"),
                asset("AAA", quantity=10, target=10, objective="accumulate_asset"),
            ),
            hours=6,
            starting_usdt=100,
        )

        result = self.run_scenario(config, lambda _symbol, index: 90 if index >= 0 else 100)

        self.assertEqual(result.swings, [])
        self.assertEqual(len(result.accumulations), 2)
        first, second = result.accumulations
        self.assertEqual([first["asset_symbol"], second["asset_symbol"]], ["AAA", "BBB"])
        self.assertAlmostEqual(first["deployed_quote_quantity"], 4, places=4)
        self.assertAlmostEqual(second["deployed_quote_quantity"], 3.84, places=3)
        self.assertAlmostEqual(result.final_usdt, 92.1601, places=3)
        self.assertAlmostEqual(
            sum(item["deployed_quote_quantity"] for item in result.accumulations),
            7.8399,
            places=3,
        )
        accumulation_actions = [
            item for item in result.actions if item["action_type"] == "accumulate_asset"
        ]
        self.assertTrue(
            all(item["reason"]["accumulation_tranche_pct"] == 4 for item in accumulation_actions)
        )
        self.assertTrue(all(item["origin_side"] == "sell" for item in result.swings))

    def test_cash_retention_accrues_from_profit_and_remains_a_fixed_floor(self):
        config = scenario(
            (asset("AAA"),),
            starting_usdt=1000,
            retention_pct=20,
        )
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 90))
        replay.swings["cash-profit"] = {
            "swing_id": "cash-profit",
            "asset_symbol": "AAA",
            "quote_symbol": "USDT",
            "origin_side": "sell",
            "trading_objective": "accumulate_cash",
            "status": "open",
            "source": "strategy",
            "opened_at_ms": replay.start_ms,
            "executions": [
                {
                    "execution_id": "cash-profit-open",
                    "side": "sell",
                    "quantity": 10,
                    "price": 100,
                    "quote_quantity": 1000,
                    "fee_amount": 0,
                    "fee_asset": "USDT",
                }
            ],
        }

        replay._execute_action(
            "AAA",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": "cash-profit",
                "requested_quantity": 10,
                "reason": {"action_type": "close", "close_reason": "profit_target"},
            },
            observed_price=90,
            timestamp_ms=replay.start_ms,
        )

        self.assertEqual(replay._free_reserve_quote(), 100)
        self.assertEqual(replay._retained_free_reserve_quote(), 20)
        self.assertEqual(replay._spendable_free_reserve_quote(), 80)
        replay.usdt -= 70
        self.assertEqual(replay._retained_free_reserve_quote(), 20)
        self.assertEqual(replay._spendable_free_reserve_quote(), 10)

    def test_accumulation_report_tracks_spendable_cash_deployment(self):
        metrics = _accumulation_metrics(
            [
                {
                    "execution_id": "buy-before-profit",
                    "action_type": "accumulate_asset",
                    "side": "buy",
                    "timestamp_ms": 10,
                    "deployed_quote_quantity": 7.0,
                    "net_asset_acquired": 1.0,
                    "target_growth_quantity": 1.0,
                    "quote_quantity": 7.0,
                    "fee_amount": 0.0,
                    "fee_asset": "USDT",
                    "asset_symbol": "AAA",
                },
                {
                    "execution_id": "buy-after-profit",
                    "action_type": "accumulate_asset",
                    "side": "buy",
                    "timestamp_ms": 30,
                    "deployed_quote_quantity": 8.0,
                    "net_asset_acquired": 1.0,
                    "target_growth_quantity": 1.0,
                    "quote_quantity": 8.0,
                    "fee_amount": 0.0,
                    "fee_asset": "USDT",
                    "asset_symbol": "AAA",
                },
            ]
        )

        self.assertAlmostEqual(metrics["overview"]["spendable_cash_deployed_quote"], 15.0)
        self.assertAlmostEqual(
            metrics["per_asset"]["AAA"]["spendable_cash_deployed_quote"],
            15.0,
        )

    def test_bargain_cash_flow_separates_recycled_cash_release_and_top_up(self):
        metrics = _bargain_cash_flow_metrics(
            [
                {
                    "status": "closed",
                    "origin_side": "sell",
                    "trading_objective": "accumulate_cash",
                    "quote_symbol": "USDT",
                    "close_reason": "profit_target",
                    "executions": [
                        {
                            "side": "sell",
                            "quantity": 10,
                            "price": 10,
                            "quote_quantity": 100,
                            "fee_amount": 1,
                            "fee_asset": "USDT",
                        },
                        {
                            "side": "buy",
                            "quantity": 10,
                            "price": 8,
                            "quote_quantity": 80,
                            "fee_amount": 0.8,
                            "fee_asset": "USDT",
                        },
                    ],
                },
                {
                    "status": "closed",
                    "origin_side": "sell",
                    "trading_objective": "accumulate_asset",
                    "quote_symbol": "USDT",
                    "close_reason": "deep_loss_cleanup",
                    "executions": [
                        {
                            "side": "sell",
                            "quantity": 10,
                            "price": 10,
                            "quote_quantity": 100,
                            "fee_amount": 1,
                            "fee_asset": "USDT",
                        },
                        {
                            "side": "buy",
                            "quantity": 10,
                            "price": 12,
                            "quote_quantity": 120,
                            "fee_amount": 1.2,
                            "fee_asset": "USDT",
                        },
                    ],
                },
            ]
        )

        overview = metrics["overview"]
        self.assertAlmostEqual(overview["committed_recycled_quote"], 179.8)
        self.assertAlmostEqual(overview["cash_released_quote"], 18.2)
        self.assertAlmostEqual(overview["spendable_top_up_quote"], 22.2)
        self.assertAlmostEqual(overview["net_cash_change_quote"], -4.0)
        burn = metrics["cleanup_cash_burn"]
        self.assertAlmostEqual(burn["gross_cleanup_top_up_quote"], 22.2)
        self.assertAlmostEqual(burn["cleanup_cash_released_quote"], 0.0)
        self.assertAlmostEqual(burn["net_cleanup_cash_consumed_quote"], 22.2)
        self.assertAlmostEqual(burn["gross_profit_cash_generated_quote"], 18.2)
        self.assertAlmostEqual(burn["ratio_pct"], 22.2 / 18.2 * 100)

    def test_cleanup_cash_burn_is_na_without_profit_cash(self):
        metrics = _bargain_cash_flow_metrics([])

        self.assertIsNone(metrics["cleanup_cash_burn"]["ratio_pct"])

    def test_profit_close_reprices_to_own_committed_cash_at_execution(self):
        config = scenario(
            (asset("AAA", objective="accumulate_asset"),),
            starting_usdt=150,
        )
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 100))
        replay.swings["asset-profit"] = {
            "swing_id": "asset-profit",
            "asset_symbol": "AAA",
            "quote_symbol": "USDT",
            "origin_side": "sell",
            "trading_objective": "accumulate_asset",
            "status": "open",
            "source": "strategy",
            "opened_at_ms": replay.start_ms,
            "executions": [
                {
                    "execution_id": "asset-profit-open",
                    "side": "sell",
                    "quantity": 1,
                    "price": 100,
                    "quote_quantity": 100,
                    "fee_amount": 0,
                    "fee_asset": "USDT",
                }
            ],
        }
        decision = {
            "action_type": "close",
            "side": "buy",
            "swing_id": "asset-profit",
            "requested_quantity": 100 / 90,
            "reason": {"action_type": "close", "close_reason": "profit_target"},
        }

        error, _ = replay._close_preflight_error(
            "AAA",
            decision,
            observed_price=95,
            available_quote=replay._close_quote_budget(decision),
        )

        self.assertIsNone(error)
        self.assertLess(decision["requested_quantity"], 100 / 90)
        self.assertAlmostEqual(replay._close_quote_budget(decision), 100)
        cleanup = {**decision, "reason": {"close_reason": "deep_loss_cleanup"}}
        self.assertAlmostEqual(replay._close_quote_budget(cleanup), 100)
        completed = replay._execute_action(
            "AAA",
            decision,
            observed_price=95,
            timestamp_ms=replay.start_ms,
        )
        self.assertTrue(completed)
        self.assertGreaterEqual(replay.usdt, 50 - 1e-8)

    def test_accumulation_never_spends_quote_committed_to_open_sell_bargain(self):
        config = scenario(
            (asset("AAA", quantity=10, target=10, objective="accumulate_asset"),),
            starting_usdt=100,
        )
        replay = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 100))
        replay.swings["committed-sell"] = {
            "swing_id": "committed-sell",
            "asset_symbol": "AAA",
            "quote_symbol": "USDT",
            "origin_side": "sell",
            "trading_objective": "accumulate_asset",
            "status": "open",
            "source": "strategy",
            "opened_at_ms": replay.start_ms,
            "executions": [
                {
                    "side": "sell",
                    "quantity": 0.8,
                    "price": 100,
                    "quote_quantity": 80,
                    "fee_amount": 0,
                    "fee_asset": "USDT",
                }
            ],
        }
        campaign = {"campaign_id": "buy", "active_side": "buy", "highest_completed_level": 0}
        signal = {
            "opportunity": "buy",
            "level": 1,
            "accumulation_level": 1,
            "rolling_change_pct": -2,
            "strategy_eligible": True,
            "trading_objective": "accumulate_asset",
            "final_tranche_pct": 50,
            "accumulation_tranche_pct": 50,
            "current_price": 100,
        }
        campaign.update(
            {
                "highest_completed_level": 1,
                "accumulation_active": True,
                "accumulation_campaign_id": "accumulation-buy",
                "accumulation_highest_completed_level": 0,
            }
        )

        decision = replay._plan_executable_action(
            "AAA",
            signal=signal,
            campaign=campaign,
            observed_price=100,
            available_quote=100,
            available_accumulation_quote=replay._free_reserve_quote(),
            timestamp_ms=replay.start_ms,
        )

        self.assertAlmostEqual(replay._free_reserve_quote(), 20)
        self.assertEqual(decision["action_type"], "accumulate_asset")
        self.assertAlmostEqual(decision["reason"]["planned_quote_to_spend"], 10)

    def test_rejected_dust_accumulation_does_not_consume_campaign_level(self):
        config = scenario(
            (asset("AAA", quantity=10, target=10, objective="accumulate_asset"),),
            hours=6,
            starting_usdt=1,
        )
        historical = dataset(config, lambda _symbol, index: 90 if index >= 0 else 100)
        historical.symbol_info["AAA"] = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.000001",
                    "maxQty": "100000000",
                    "stepSize": "0.000001",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "5"},
            ]
        }

        replay = SpotPortfolioBacktester(config, historical)
        result = replay.run()

        self.assertEqual(result.accumulations, [])
        self.assertEqual(result.swings, [])
        self.assertEqual(replay.campaigns["AAA"]["highest_completed_level"], 2)
        self.assertEqual(
            replay.campaigns["AAA"]["accumulation_highest_completed_level"],
            0,
        )
        self.assertEqual(result.rejections, [])
        self.assertEqual(len(result.deferred_candidates), 1)
        deferred = result.deferred_candidates[0]
        self.assertGreater(deferred["evaluation_count"], 1)
        self.assertIn("minimum $5", deferred["reason"])
        report = build_spot_backtest_report(result)
        self.assertEqual(report["rejected_orders"], 0)
        self.assertEqual(report["deferred_candidates"]["candidates"], 1)
        self.assertEqual(
            report["deferred_candidates"]["evaluations"],
            deferred["evaluation_count"],
        )

    def test_all_accumulation_tranches_use_the_same_exchange_order_filters(self):
        config = scenario(
            (asset("AAA", quantity=10, target=10, objective="accumulate_asset"),),
            starting_usdt=100,
        )
        historical = dataset(config, lambda _symbol, _index: 1)
        historical.symbol_info["AAA"] = {
            "filters": [
                {
                    "filterType": "MARKET_LOT_SIZE",
                    "minQty": "0.001",
                    "maxQty": "100000000",
                    "stepSize": "0.001",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "20"},
            ]
        }

        replay = SpotPortfolioBacktester(config, historical)
        for level, tranche_pct in enumerate((1, 3, 5, 10), start=1):
            quantity = (100 * tranche_pct / 100) / 1.001
            replay._execute_action(
                "AAA",
                {
                    "action_type": "accumulate_asset",
                    "side": "buy",
                    "requested_quantity": quantity,
                    "action_key": f"accumulate:{level}",
                    "signal": {"level": level},
                },
                observed_price=1,
                timestamp_ms=replay.start_ms,
            )

        self.assertEqual(replay.usdt, 100)
        self.assertEqual(replay.assets["AAA"].target_quantity, 10)
        self.assertEqual(replay.accumulations, [])
        self.assertEqual(len(replay.rejections), 4)
        self.assertTrue(all("minimum $20" in item["reason"] for item in replay.rejections))

    def test_cold_storage_and_full_floor_cannot_be_sold(self):
        config = scenario(
            (
                asset("COLD", binance=0, cold=100, minimum=0),
                asset("LOCK", minimum=100),
            ),
            hours=6,
        )
        result = self.run_scenario(config, lambda _symbol, index: 110 if index >= 0 else 100)

        self.assertEqual(result.actions, [])
        self.assertEqual(result.assets["COLD"].cold_storage_quantity, 100)

    def test_unset_objective_is_valued_but_does_not_trade(self):
        config = scenario((asset("AAA", objective=None),), hours=6)
        result = self.run_scenario(config, lambda _symbol, index: 120 if index >= 0 else 100)

        self.assertEqual(result.actions, [])
        self.assertEqual(result.equity[-1]["treasury_value"], 12000 + config.starting_usdt)

    def test_progressive_levels_open_independent_swings_without_duplicates(self):
        config = scenario((asset("AAA", minimum=0),), hours=8)

        def prices(_symbol, index):
            if index < 0:
                return 100
            return 106 if index < 2 else 109

        result = self.run_scenario(config, prices)
        opens = [item for item in result.actions if item["action_type"] == "open"]

        self.assertEqual([item["signal_level"] for item in opens], [1, 2])
        self.assertEqual(len({item["swing_id"] for item in opens}), 2)

    def test_profitable_close_has_priority_and_open_swing_is_not_forced_closed(self):
        config = scenario((asset("AAA", minimum=0),), hours=8)
        prices = lambda _symbol, index: 111 if 0 <= index < 3 else 100

        result = self.run_scenario(config, prices)

        self.assertEqual(result.actions[0]["action_type"], "open")
        self.assertEqual(result.actions[1]["action_type"], "close")
        self.assertLessEqual(
            max(
                sum(1 for item in result.actions if item["asset_symbol"] == "AAA" and item["timestamp_ms"] == ts)
                for ts in {item["timestamp_ms"] for item in result.actions}
            ),
            1,
        )

        falling = self.run_scenario(
            scenario((asset("BBB"),), hours=6),
            lambda _symbol, index: 111 if index >= 0 else 100,
        )
        self.assertEqual(falling.swings[0]["status"], "open")

    def test_accumulate_cash_and_accumulate_asset_settlement(self):
        cash_config = scenario((asset("CASH", minimum=0),), hours=8)
        prices = lambda _symbol, index: 111 if 0 <= index < 3 else 100
        cash_result = self.run_scenario(cash_config, prices)
        cash_report = build_spot_backtest_report(cash_result)

        self.assertGreater(
            cash_report["per_asset"]["CASH"]["objective_metrics"]["realized_quote_cash_generated"],
            0,
        )
        cash_performance = cash_report["per_asset"]["CASH"]["capital_performance"]
        self.assertGreater(cash_performance["accumulated_cash_gain"], 0)
        self.assertLess(cash_performance["effective_entry_cost"], 120)
        self.assertAlmostEqual(
            cash_performance["total_gain"],
            cash_performance["market_gain"]
            + cash_performance["accumulated_cash_gain"]
            + cash_performance["open_bargain_pnl"],
        )
        self.assertEqual(cash_result.assets["CASH"].target_quantity, 100)
        self.assertAlmostEqual(
            sum(
                float(item["capital_performance"]["total_gain"] or 0.0)
                for item in cash_report["per_asset"].values()
            ),
            cash_report["portfolio"]["total_gain_on_initial_capital"],
        )

        asset_config = scenario(
            (asset("COIN", minimum=0, objective="accumulate_asset"),),
            hours=8,
        )
        asset_result = self.run_scenario(asset_config, prices)
        asset_report = build_spot_backtest_report(asset_result)
        asset_performance = asset_report["per_asset"]["COIN"]["capital_performance"]

        self.assertGreater(asset_result.assets["COIN"].target_quantity, 100)
        self.assertGreater(asset_performance["accumulated_asset_quantity"], 0)
        self.assertGreater(asset_performance["settled_quantity"], 100)
        self.assertLess(asset_performance["effective_entry_cost"], 120)
        self.assertEqual(len(asset_result.target_history), 1)
        self.assertEqual(len({item["swing_id"] for item in asset_result.target_history}), 1)
        self.assertAlmostEqual(
            sum(
                float(item["capital_performance"]["total_gain"] or 0.0)
                for item in asset_report["per_asset"].values()
            ),
            asset_report["portfolio"]["total_gain_on_initial_capital"],
        )

    def test_asset_performance_subtracts_reserve_deployment_cost_once(self):
        performance = _asset_capital_performance(
            asset("AAA", quantity=1, target=1, objective="accumulate_asset"),
            [],
            [
                {
                    "net_asset_acquired": 0.5,
                    "deployed_quote_quantity": 5.0,
                }
            ],
            initial_price=10.0,
            final_price=20.0,
        )

        self.assertEqual(performance["initial_capital"], 10.0)
        self.assertEqual(performance["settled_quantity"], 1.5)
        self.assertEqual(performance["reserve_deployment_quote_cost"], 5.0)
        self.assertEqual(performance["reserve_deployment_pnl"], 5.0)
        self.assertEqual(performance["market_gain"], 15.0)
        self.assertEqual(performance["total_gain"], 15.0)

    def test_losing_asset_swing_does_not_ratchet(self):
        config = scenario(
            (asset("AAA", minimum=0, objective="accumulate_asset"),),
            hours=6,
        )
        result = self.run_scenario(config, lambda _symbol, index: 111 if index >= 0 else 100)

        self.assertEqual(result.target_history, [])
        self.assertEqual(result.assets["AAA"].target_quantity, 100)

    def test_hodl_benchmark_matches_no_trade_starting_state(self):
        config = scenario((asset("AAA", objective=None),), hours=6, starting_usdt=500)
        result = self.run_scenario(config, lambda _symbol, index: 120 if index >= 0 else 100)
        report = build_spot_backtest_report(result)

        self.assertEqual(
            report["portfolio"]["final_treasury_value"],
            report["portfolio"]["hodl_final_treasury_value"],
        )
        self.assertEqual(report["portfolio"]["difference_vs_hodl"], 0)
        performance = report["per_asset"]["AAA"]["capital_performance"]
        self.assertEqual(performance["initial_capital"], 12000)
        self.assertEqual(performance["effective_entry_cost"], 120)
        self.assertEqual(performance["market_gain"], 0)
        self.assertEqual(performance["accumulated_cash_gain"], 0)
        self.assertEqual(performance["open_bargain_pnl"], 0)
        self.assertEqual(performance["total_gain"], 0)
        self.assertEqual(performance["initial_price"], 120)
        starting = report["per_asset"]["AAA"]["starting"]
        self.assertEqual(starting["entry_cost"], 120)
        self.assertEqual(starting["entry_cost_source"], "start_candle_open")
        self.assertNotIn("configured_entry_cost", starting)
        self.assertEqual(result.assets["AAA"].average_cost, 120)
        self.assertEqual(report["portfolio"]["initial_invested_capital"], 12500)
        self.assertEqual(report["portfolio"]["total_gain_on_initial_capital"], 0)
        self.assertEqual(report["portfolio"]["edge_vs_hodl_pct_points"], 0)
        self.assertEqual(report["success_metrics"]["free_reserve"]["quote"], 500)
        self.assertEqual(
            report["success_metrics"]["free_reserve"]["pct_of_initial_invested_capital"],
            4,
        )
        self.assertEqual(
            report["success_metrics"]["asset_recovery"]["average_effective_quantity_pct"],
            100,
        )

    def test_report_chart_uses_only_uncommitted_free_reserve(self):
        current_row = {
            "shared_usdt": 757.56,
            "shared_usdt_reserved": 743.55,
            "shared_usdt_available": 14.01,
            "shared_usdt_retained": 8.0,
            "shared_usdt_spendable": 6.01,
        }
        legacy_row = {
            "shared_usdt": "757.56",
            "shared_usdt_reserved": "743.55",
        }

        self.assertEqual(_free_reserve(current_row), 14.01)
        self.assertEqual(_retained_reserve(current_row), 8.0)
        self.assertEqual(_spendable_reserve(current_row), 6.01)
        self.assertAlmostEqual(_free_reserve(legacy_row), 14.01)
        self.assertEqual(_retained_reserve(legacy_row), 0)
        self.assertAlmostEqual(_spendable_reserve(legacy_row), 14.01)

    def test_fee_slippage_and_artifacts_are_explicit(self):
        config = scenario(
            (asset("AAA", quantity=10, target=10),),
            hours=6,
            starting_usdt=1000,
            fee_rate=0.001,
            slippage_bps=100,
        )
        result = self.run_scenario(config, lambda _symbol, index: 111 if index >= 0 else 100)

        execution = result.executions[0]
        self.assertAlmostEqual(execution["price"], 109.89)
        self.assertAlmostEqual(execution["fee_amount"], execution["quote_quantity"] * 0.001)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = write_spot_backtest_artifacts(result, tmp)
            self.assertTrue((Path(tmp) / "summary.json").exists())
            self.assertTrue((Path(tmp) / "equity.csv").exists())
            self.assertTrue((Path(tmp) / "swings.json").exists())
            self.assertTrue((Path(tmp) / "waiter_cleanup.json").exists())
            self.assertTrue((Path(tmp) / "waiter_cleanup_reasons.csv").exists())
            self.assertTrue((Path(tmp) / "deferred_candidates.csv").exists())
            self.assertTrue((Path(tmp) / "scenario.resolved.yaml").exists())
            report_html = (Path(tmp) / "report.html").read_text(encoding="utf-8")
            self.assertIn("Scrooge Research", report_html)
            self.assertIn("Vault Value", report_html)
            self.assertIn("Final Allocation", report_html)
            self.assertIn("Free Reserve", report_html)
            self.assertIn("deferred evaluations", report_html)
            self.assertIn("Free Reserve Split", report_html)
            self.assertIn('"freeReserve"', report_html)
            self.assertIn('"protectedReserve"', report_html)
            self.assertIn('"spendableReserve"', report_html)
            self.assertIn("Bargain History", report_html)
            self.assertIn("Bargain Analytics", report_html)
            self.assertIn("Performance Breakdown", report_html)
            self.assertIn("Duration vs Return", report_html)
            self.assertIn("Final Inventory", report_html)
            self.assertIn("Committed Buyback", report_html)
            self.assertIn("Effective Final", report_html)
            self.assertIn("HODL Asset Value", report_html)
            self.assertIn("Asset Delta vs HODL", report_html)
            self.assertIn("Delta vs HODL", report_html)
            self.assertIn("Waiter Cleanup", report_html)
            self.assertNotIn("Cleanup-resolved Lifecycle PnL", report_html)
            self.assertNotIn("Bargain Health", report_html)
            self.assertNotIn("Inventory at settlement", report_html)
            self.assertIn('"bargainScatter"', report_html)
            self.assertIn('"breakdowns"', report_html)
            self.assertIn("Entry Cost", report_html)
            self.assertIn("Total Gain", report_html)
            self.assertIn("Final Price", report_html)
            self.assertIn('"swingHistory"', report_html)
            self.assertIn('"bargainAnalysis"', report_html)
            self.assertIn(result.swings[0]["swing_id"], report_html)
            self.assertEqual(artifacts["report"]["scenario"]["asset_order"], ["AAA"])
            self.assertIn("shared_usdt_reserved", result.equity[-1])
            self.assertIn(
                "maximum_simultaneously_underwater_sell_origin_swings",
                artifacts["report"]["bad_cases"],
            )
            self.assertIn("breakdowns", artifacts["report"]["bargain_analysis"])

    def test_compact_artifacts_keep_summary_without_large_event_files(self):
        config = scenario((asset("AAA"),), hours=2, starting_usdt=1000)
        result = self.run_scenario(config, lambda _symbol, _index: 100)

        with tempfile.TemporaryDirectory() as tmp:
            write_spot_backtest_artifacts(result, tmp, artifact_mode="compact")
            target = Path(tmp)

            self.assertTrue((target / "summary.json").exists())
            self.assertTrue((target / "waiter_cleanup.json").exists())
            self.assertTrue((target / "scenario.resolved.json").exists())
            self.assertTrue((target / "monthly.csv").exists())
            self.assertFalse((target / "actions.csv").exists())
            self.assertFalse((target / "signals.csv").exists())
            self.assertFalse((target / "swings.json").exists())
            self.assertFalse((target / "report.html").exists())

    def test_cleanup_close_uses_simulated_executor_and_persists_reason_and_fee(self):
        config = scenario(
            (asset("AAA", minimum=0),),
            hours=6,
            starting_usdt=5000,
            fee_rate=0.001,
        )
        engine = SpotPortfolioBacktester(config, dataset(config, lambda _symbol, _index: 80))
        engine.swings["waiter"] = {
            "swing_id": "waiter",
            "account_key": "spot_backtest",
            "asset_symbol": "AAA",
            "quote_symbol": "USDT",
            "origin_side": "buy",
            "trading_objective": "accumulate_cash",
            "status": "open",
            "source": "strategy",
            "opened_at_ms": engine.start_ms - 30 * 24 * HOUR_MS,
            "closed_at_ms": None,
            "executions": [
                {
                    "execution_id": "waiter-open",
                    "side": "buy",
                    "quantity": 10,
                    "price": 100,
                    "quote_quantity": 1000,
                    "fee_amount": 0,
                    "fee_asset": "USDT",
                }
            ],
        }
        reason = {
            "action_type": "close",
            "close_reason": "age_l3_cleanup",
            "required_cleanup_level": 3,
            "actual_reverse_signal_level": 4,
            "unrealized_pnl_before_cleanup": -200,
            "unrealized_pnl_pct_before_cleanup": -20,
            "capacity_pressure": False,
        }

        engine._execute_action(
            "AAA",
            {
                "action_type": "close",
                "side": "sell",
                "swing_id": "waiter",
                "requested_quantity": 10,
                "reason": reason,
            },
            observed_price=80,
            timestamp_ms=engine.start_ms,
        )

        closed = engine.swings["waiter"]
        self.assertEqual(closed["status"], "closed")
        self.assertEqual(closed["close_reason"], "age_l3_cleanup")
        self.assertEqual(closed["close_context"], reason)
        self.assertAlmostEqual(closed["executions"][-1]["fee_amount"], 0.8)
        self.assertEqual(closed["executions"][-1]["reason"]["close_reason"], "age_l3_cleanup")

    def test_template_and_exported_current_treasury_are_reviewable_scenarios(self):
        template = load_spot_backtest_scenario("config/spot_backtest.template.yaml")
        self.assertEqual(len(template.assets), 10)
        self.assertTrue(all(item.quantity == 0 for item in template.assets))
        self.assertFalse(template.waiter_cleanup.enabled)
        self.assertEqual(template.progression.close_profit_pct, 5)
        self.assertEqual(template.initial_goal_policy, "pure_rv")
        control = load_spot_backtest_scenario("config/spot_backtest.template.yaml", close_profit_pct_override=10)
        self.assertEqual(control.initial_goal_policy, "fixed")
        self.assertEqual(control.progression.close_profit_pct, 10)
        self.assertEqual(template.signal.accumulation_levels_pct, (10.0, 15.0, 20.0, 30.0))
        self.assertEqual(template.signal.accumulation_cooldown_hours, 24.0)
        self.assertEqual(template.signal.accumulation_min_price_improvement_pct, 3.0)
        self.assertEqual(template.signal.accumulation_rearm_recovery_pct, 10.0)
        self.assertEqual(template.signal.accumulation_rearm_signal_above_pct, -5.0)
        self.assertEqual(template.signal.accumulation_rearm_confirmation_hours, 12.0)
        self.assertEqual(template.interval, "1m")
        self.assertEqual(template.warmup_candles, 1440)

        snapshot = {
            "holdings": [
                {
                    "asset_symbol": "USDT",
                    "quantity": 500,
                    "is_dry_powder": True,
                },
                {
                    "asset_symbol": "USDC",
                    "quantity": 25,
                    "is_dry_powder": True,
                },
                {
                    "asset_symbol": "NEAR",
                    "quantity": 1000,
                    "average_cost": 1.997,
                    "target_quantity": 1000,
                    "minimum_holding_pct": 80,
                    "trading_objective": "accumulate_asset",
                    "custody": {
                        "binance": {"quantity": 750},
                        "cold_storage": {"quantity": 250},
                        "unassigned": {"quantity": 0},
                    },
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "current.yaml"
            with patch(
                "api.services.portfolio_service.load_portfolio_snapshot",
                return_value=(snapshot, ["review me"]),
            ):
                export_current_treasury_scenario(
                    path,
                    start="2025-09-23",
                    end="2026-09-23",
                )
            exported = load_spot_backtest_scenario(path)

        self.assertEqual(exported.starting_usdt, 500)
        self.assertEqual(exported.assets[0].symbol, "NEAR")
        self.assertEqual(exported.assets[0].binance_quantity, 750)
        self.assertEqual(exported.assets[0].cold_storage_quantity, 250)
        self.assertFalse(exported.waiter_cleanup.enabled)
        self.assertEqual(exported.progression.close_profit_pct, 5)
        self.assertEqual(exported.initial_goal_policy, "pure_rv")
        self.assertEqual(exported.signal.accumulation_levels_pct, (10.0, 15.0, 20.0, 30.0))
        self.assertEqual(exported.signal.accumulation_cooldown_hours, 24.0)
        self.assertEqual(exported.interval, "1m")
        self.assertEqual(exported.warmup_candles, 1440)
        self.assertEqual(exported.metadata["export_warnings"][0], "review me")
        self.assertIn("Excluded USDC", exported.metadata["export_warnings"][1])

    def test_scenario_rejects_inconsistent_custody(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenario.yaml"
            path.write_text(
                """
spot_backtest:
  start: 2026-01-01
  end: 2026-02-01
  assets:
    BTC:
      quantity: 2
      custody: {binance: 1, cold_storage: 0}
""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "custody totals"):
                load_spot_backtest_scenario(path)

    def test_scenario_preserves_explicit_history_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenario.yaml"
            path.write_text(
                """
spot_backtest:
  start: 2026-03-25
  end: 2026-09-24
  assets:
    GRAM:
      quantity: 1000
      custody: {binance: 1000}
      history_segments:
        - market_symbol: TONUSDT
          end: 2026-06-30T03:00:00Z
        - market_symbol: GRAMUSDT
          start: 2026-07-02T08:00:00Z
""",
                encoding="utf-8",
            )

            loaded = load_spot_backtest_scenario(path)

        self.assertEqual([item.market_symbol for item in loaded.assets[0].history_segments], ["TONUSDT", "GRAMUSDT"])
        self.assertEqual(loaded.assets[0].history_segments[0].end, datetime(2026, 6, 30, 3, tzinfo=UTC))


if __name__ == "__main__":
    unittest.main()
