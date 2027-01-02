import logging
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from api.services.portfolio_service import _asset_intelligence
from bot.spot_execution import SpotOrderValidationError
from core.spot_signal import evaluate_rolling_24h_opportunity
from bot.spot_strategy import ProgressiveSpotSwingExecutor
from core.runtime_db import (
    append_spot_swing_execution,
    apply_spot_accumulation_target_ratchet,
    apply_spot_swing_target_ratchet,
    attach_spot_intelligence,
    bootstrap_runtime_db,
    complete_spot_accumulation_ladder_level,
    complete_spot_strategy_campaign_level,
    create_spot_order_intent,
    create_spot_swing,
    ensure_spot_strategy_action,
    initialize_spot_strategy_campaign_capacity,
    list_portfolio_asset_policies,
    list_spot_accumulation_target_ratchets,
    list_spot_strategy_actions,
    list_spot_swings,
    load_spot_order_intent,
    load_spot_signal_snapshot,
    load_spot_strategy_campaign,
    reconcile_spot_accumulation_ladder_progress,
    reconcile_spot_strategy_campaign_progress,
    save_spot_signal_snapshot,
    sync_spot_accumulation_ladder,
    sync_spot_strategy_campaign,
    upsert_portfolio_asset_policy,
    update_spot_strategy_action,
    update_spot_order_intent,
)
from core.spot_progression import (
    ProgressiveSwingConfig,
    initialize_sell_campaign_capacity,
    plan_opening_quantity,
    plan_profitable_close,
    plan_treasury_accumulation,
    policy_sellable_reference,
)
from core.spot_strategy import (
    plan_spot_strategy_action,
    transition_spot_accumulation_ladder,
    transition_spot_strategy_campaign,
)
from core.spot_swing import calculate_swing_economics
from core.spot_waiter_cleanup import WaiterCleanupConfig


class ProgressiveSwingDomainTests(unittest.TestCase):
    def test_policy_sellable_reference_uses_only_current_target_and_minimum(self):
        self.assertEqual(policy_sellable_reference(1000, 60), 400)
        self.assertEqual(policy_sellable_reference(2000, 75), 500)
        self.assertEqual(policy_sellable_reference(1100, 60), 440)

    def test_campaign_capacity_boundary_uses_full_deploy_at_exactly_25_pct(self):
        expected = ((400, 200, "normal"), (300, 150, "normal"), (101, 50.5, "normal"),
                    (100, 100, "full_deploy"), (80, 80, "full_deploy"))
        for remaining, capacity, mode in expected:
            with self.subTest(remaining=remaining):
                campaign = initialize_sell_campaign_capacity(
                    {"active_side": "sell", "campaign_id": f"sell-{remaining}"},
                    {
                        "target_quantity": 1000,
                        "minimum_holding_pct": 60,
                        "policy_sellable_quantity": remaining,
                    },
                )
                self.assertEqual(campaign["campaign_capacity_quantity"], capacity)
                self.assertEqual(campaign["campaign_capacity_mode"], mode)

    def test_fixed_level_allocations_follow_signal_tranches(self):
        campaign = initialize_sell_campaign_capacity(
            {"active_side": "sell", "campaign_id": "sell-fixed"},
            {
                "target_quantity": 1000,
                "minimum_holding_pct": 60,
                "policy_sellable_quantity": 400,
            },
        )
        expected = {1: 20, 2: 40, 3: 60, 4: 80}
        for level, quantity in expected.items():
            with self.subTest(level=level):
                plan = plan_opening_quantity(
                    {
                        "opportunity": "sell",
                        "base_tranche_pct": level * 10,
                    },
                    {"immediately_sellable_quantity": 400},
                    campaign,
                )
                self.assertEqual(plan["quantity"], quantity)

    def test_active_campaign_snapshot_does_not_resize_after_target_change(self):
        started = initialize_sell_campaign_capacity(
            {"active_side": "sell", "campaign_id": "sell-frozen"},
            {
                "target_quantity": 1000,
                "minimum_holding_pct": 60,
                "policy_sellable_quantity": 300,
            },
        )
        resumed = initialize_sell_campaign_capacity(
            started,
            {
                "target_quantity": 1100,
                "minimum_holding_pct": 60,
                "policy_sellable_quantity": 260,
            },
        )
        self.assertEqual(resumed["campaign_start_policy_sellable_reference"], 400)
        self.assertEqual(resumed["campaign_capacity_quantity"], 150)

    def test_current_policy_and_exchange_inventory_cap_frozen_budget(self):
        campaign = {
            "active_side": "sell",
            "campaign_id": "sell-capped",
            "campaign_capacity_quantity": 200,
            "campaign_consumed_quantity": 140,
        }
        plan = plan_opening_quantity(
            {"opportunity": "sell", "base_tranche_pct": 40},
            {"immediately_sellable_quantity": 25},
            campaign,
        )
        self.assertEqual(plan["quantity"], 25)

    def test_campaign_capacity_uses_custody_sellable_and_order_uses_immediate_inventory(self):
        campaign = initialize_sell_campaign_capacity(
            {"active_side": "sell", "campaign_id": "sell-cold-storage"},
            {
                "target_quantity": 1000,
                "minimum_holding_pct": 20,
                "policy_sellable_quantity": 800,
                "custody_sellable_quantity": 300,
                "immediately_sellable_quantity": 100,
            },
        )
        plan = plan_opening_quantity(
            {"opportunity": "sell", "base_tranche_pct": 100},
            {"immediately_sellable_quantity": 100},
            campaign,
        )

        self.assertEqual(campaign["campaign_start_remaining_sellable_quantity"], 300)
        self.assertEqual(campaign["campaign_capacity_quantity"], 150)
        self.assertEqual(plan["requested_level_quantity"], 150)
        self.assertEqual(plan["quantity"], 100)

    def test_sell_tranche_uses_frozen_campaign_capacity(self):
        plan = plan_opening_quantity(
            {
                "opportunity": "sell",
                "trading_objective": "accumulate_cash",
                "final_tranche_pct": 25,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )

        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["campaign_capacity_quantity"], 100)
        self.assertEqual(plan["quantity"], 25)

    def test_zero_minimum_holding_exposes_full_target_capacity(self):
        plan = plan_opening_quantity(
            {
                "opportunity": "sell",
                "trading_objective": "accumulate_cash",
                "final_tranche_pct": 25,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 0},
        )

        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["campaign_capacity_quantity"], 500)
        self.assertEqual(plan["quantity"], 125)

    def test_buy_signal_never_opens_a_bargain(self):
        plan = plan_opening_quantity(
            {
                "opportunity": "buy",
                "trading_objective": "accumulate_asset",
                "final_tranche_pct": 20,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80},
        )

        self.assertFalse(plan["eligible"])
        self.assertEqual(plan["reason"], "no_opening_opportunity")

    def test_accumulate_cash_buy_signal_does_not_open_bargain(self):
        decision = plan_spot_strategy_action(
            {
                "opportunity": "buy",
                "level": 1,
                "strategy_eligible": True,
                "trading_objective": "accumulate_cash",
                "final_tranche_pct": 25,
                "current_price": 5,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80, "market_price": 5},
            {"active_side": "buy", "highest_completed_level": 0, "campaign_id": "buy-campaign"},
            [],
            available_quote=1000,
            available_accumulation_quote=40,
        )

        self.assertEqual(decision["action_type"], "campaign_only")
        self.assertEqual(decision["requested_quantity"], 0)
        self.assertNotIn("swing_id", decision)

    def test_accumulate_asset_buy_uses_a_fraction_of_free_reserve(self):
        plan = plan_treasury_accumulation(
            {
                "opportunity": "buy",
                "accumulation_tranche_pct": 25,
            },
            free_reserve_quote=40,
            current_price=5,
            config=ProgressiveSwingConfig(
                estimated_fee_rate=0,
            ),
        )

        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["quote_to_spend"], 10)
        self.assertEqual(plan["quantity"], 2)

    def test_accumulation_does_not_use_bargain_tranches(self):
        plan = plan_treasury_accumulation(
            {"opportunity": "buy", "base_tranche_pct": 10, "final_tranche_pct": 25},
            free_reserve_quote=40,
            current_price=5,
        )

        self.assertFalse(plan["eligible"])
        self.assertEqual(plan["quantity"], 0)

    def test_accumulate_asset_buy_uses_the_level_specific_reserve_tranche(self):
        plan = plan_treasury_accumulation(
            {
                "opportunity": "buy",
                "level": 4,
                "accumulation_tranches_pct": [1, 3, 5, 10],
            },
            free_reserve_quote=100,
            current_price=10,
            config=ProgressiveSwingConfig(
                estimated_fee_rate=0,
            ),
        )

        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["tranche_pct"], 10)
        self.assertEqual(plan["quote_to_spend"], 10)
        self.assertEqual(plan["quantity"], 1)

    def test_accumulate_asset_buy_is_a_standalone_treasury_action(self):
        decision = plan_spot_strategy_action(
            {
                "opportunity": "buy",
                "level": 2,
                "strategy_eligible": True,
                "trading_objective": "accumulate_asset",
                "accumulation_tranche_pct": 25,
                "accumulation_level": 2,
                "rolling_change_pct": -4,
                "current_price": 5,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80, "market_price": 5},
            {
                "active_side": "buy",
                "highest_completed_level": 2,
                "campaign_id": "buy-campaign",
                "accumulation_active": True,
                "accumulation_campaign_id": "accumulation-campaign",
                "accumulation_highest_completed_level": 1,
            },
            [],
            available_quote=1000,
            available_accumulation_quote=40,
            config=ProgressiveSwingConfig(
                estimated_fee_rate=0,
            ),
        )

        self.assertEqual(decision["action_type"], "accumulate_asset")
        self.assertEqual(decision["requested_quantity"], 2)
        self.assertNotIn("swing_id", decision)

    def test_accumulate_asset_direct_l1_to_l4_jump_uses_all_missing_tranches(self):
        decision = plan_spot_strategy_action(
            {
                "opportunity": "buy",
                "level": 4,
                "strategy_eligible": True,
                "trading_objective": "accumulate_asset",
                "accumulation_level": 4,
                "rolling_change_pct": -10,
                "current_price": 10,
                "base_tranches_pct": [10, 20, 30, 40],
                "accumulation_tranches_pct": [1, 3, 5, 10],
                "accumulation_tranche_pct": 10,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80, "market_price": 10},
            {
                "active_side": "buy",
                "highest_completed_level": 4,
                "campaign_id": "buy-campaign",
                "accumulation_active": True,
                "accumulation_campaign_id": "accumulation-campaign",
                "accumulation_highest_completed_level": 1,
            },
            [],
            available_quote=1000,
            available_accumulation_quote=100,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )

        self.assertEqual(decision["action_type"], "accumulate_asset")
        self.assertEqual(decision["reason"]["accumulation_tranche_pct"], 18)
        self.assertEqual(decision["reason"]["planned_quote_to_spend"], 18)
        self.assertEqual(decision["requested_quantity"], 1.8)

    def test_higher_accumulation_level_waits_until_price_improves(self):
        signal = {
            "opportunity": "buy",
            "level": 4,
            "strategy_eligible": True,
            "trading_objective": "accumulate_asset",
            "accumulation_level": 4,
            "rolling_change_pct": -10,
            "base_tranches_pct": [10, 20, 30, 40],
            "accumulation_tranches_pct": [1, 3, 5, 10],
        }
        holding = {
            "target_quantity": 1000,
            "minimum_holding_pct": 80,
            "market_price": 10,
        }
        campaign = {
            "active_side": "buy",
            "highest_completed_level": 4,
            "campaign_id": "buy-price-guard",
            "accumulation_active": True,
            "accumulation_campaign_id": "accumulation-price-guard",
            "accumulation_highest_completed_level": 1,
            "last_accumulation_opening_price": 10,
        }

        equal_price = plan_spot_strategy_action(
            {**signal, "current_price": 10},
            holding,
            campaign,
            [],
            available_quote=100,
            available_accumulation_quote=100,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )
        higher_price = plan_spot_strategy_action(
            {**signal, "current_price": 10.1},
            holding,
            campaign,
            [],
            available_quote=100,
            available_accumulation_quote=100,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )
        improved = plan_spot_strategy_action(
            {**signal, "current_price": 9.6},
            holding,
            campaign,
            [],
            available_quote=100,
            available_accumulation_quote=100,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )

        self.assertEqual(equal_price["action_type"], "hold")
        self.assertEqual(
            equal_price["reason"]["hold_reason"],
            "accumulation_price_improvement_not_reached",
        )
        self.assertEqual(higher_price["action_type"], "hold")
        self.assertEqual(improved["action_type"], "accumulate_asset")
        self.assertEqual(improved["reason"]["accumulation_tranche_pct"], 18)
        self.assertEqual(improved["reason"]["maximum_opening_price_exclusive"], 9.7)

    def test_deeper_accumulation_level_does_not_wait_for_intercycle_cooldown(self):
        hour_ms = 60 * 60 * 1000
        decision = plan_spot_strategy_action(
            {
                "opportunity": "buy",
                "level": 4,
                "strategy_eligible": True,
                "trading_objective": "accumulate_asset",
                "accumulation_level": 2,
                "rolling_change_pct": -15,
                "current_price": 96,
                "current_at_ms": 2 * hour_ms,
                "accumulation_cooldown_hours": 24,
                "accumulation_min_price_improvement_pct": 3,
                "accumulation_tranches_pct": [1, 3, 5, 10],
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80, "market_price": 96},
            {
                "active_side": "buy",
                "campaign_id": "buy-campaign",
                "highest_completed_level": 4,
                "accumulation_active": True,
                "accumulation_cycle_id": "accumulation-cycle",
                "accumulation_highest_completed_level": 1,
                "last_accumulation_opening_price": 100,
                "accumulation_last_executed_at_ms": hour_ms,
            },
            [],
            available_quote=100,
            available_accumulation_quote=100,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )

        self.assertEqual(decision["action_type"], "accumulate_asset")
        self.assertEqual(decision["signal_level"], 2)

    def test_all_accumulation_levels_can_execute_within_one_day(self):
        hour_ms = 60 * 60 * 1000
        campaign = {
            "active_side": "buy",
            "campaign_id": "buy-campaign",
            "highest_completed_level": 4,
            "accumulation_active": True,
            "accumulation_cycle_id": "accumulation-cycle",
            "accumulation_highest_completed_level": 0,
        }
        fills = (
            (1, 90.0, hour_ms),
            (2, 84.0, 3 * hour_ms),
            (3, 78.0, 5 * hour_ms),
            (4, 68.0, 7 * hour_ms),
        )

        executed_levels = []
        for level, price, signal_at_ms in fills:
            decision = plan_spot_strategy_action(
                {
                    "opportunity": "buy",
                    "level": 4,
                    "strategy_eligible": True,
                    "trading_objective": "accumulate_asset",
                    "accumulation_level": level,
                    "rolling_change_pct": -(10, 15, 20, 30)[level - 1],
                    "current_price": price,
                    "current_at_ms": signal_at_ms,
                    "accumulation_cooldown_hours": 24,
                    "accumulation_min_price_improvement_pct": 3,
                    "accumulation_tranches_pct": [1, 3, 5, 10],
                },
                {
                    "target_quantity": 1000,
                    "minimum_holding_pct": 80,
                    "market_price": price,
                },
                campaign,
                [],
                available_quote=100,
                available_accumulation_quote=100,
                config=ProgressiveSwingConfig(estimated_fee_rate=0),
            )
            self.assertEqual(decision["action_type"], "accumulate_asset")
            executed_levels.append(decision["signal_level"])
            campaign["accumulation_highest_completed_level"] = level
            campaign["last_accumulation_opening_price"] = price
            campaign["accumulation_last_executed_at_ms"] = signal_at_ms

        self.assertEqual(executed_levels, [1, 2, 3, 4])

    def test_first_level_after_rearm_observes_intercycle_cooldown(self):
        hour_ms = 60 * 60 * 1000
        decision = plan_spot_strategy_action(
            {
                "opportunity": "buy",
                "level": 4,
                "strategy_eligible": True,
                "trading_objective": "accumulate_asset",
                "accumulation_level": 1,
                "rolling_change_pct": -10,
                "current_price": 90,
                "current_at_ms": 2 * hour_ms,
                "accumulation_cooldown_hours": 24,
                "accumulation_tranches_pct": [1, 3, 5, 10],
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80, "market_price": 90},
            {
                "active_side": "buy",
                "campaign_id": "buy-campaign",
                "highest_completed_level": 4,
                "accumulation_active": True,
                "accumulation_cycle_id": "new-accumulation-cycle",
                "accumulation_highest_completed_level": 0,
                "accumulation_last_executed_at_ms": hour_ms,
            },
            [],
            available_quote=100,
            available_accumulation_quote=100,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )

        self.assertEqual(decision["action_type"], "hold")
        self.assertEqual(decision["reason"]["hold_reason"], "accumulation_cooldown")

    def test_accumulation_fails_closed_without_an_explicit_free_reserve_projection(self):
        decision = plan_spot_strategy_action(
            {
                "opportunity": "buy",
                "level": 1,
                "strategy_eligible": True,
                "trading_objective": "accumulate_asset",
                "final_tranche_pct": 25,
                "accumulation_level": 1,
                "rolling_change_pct": -2,
                "current_price": 5,
            },
            {"target_quantity": 1000, "minimum_holding_pct": 80, "market_price": 5},
            {
                "active_side": "buy",
                "highest_completed_level": 1,
                "campaign_id": "buy-campaign",
                "accumulation_active": True,
                "accumulation_campaign_id": "accumulation-campaign",
                "accumulation_highest_completed_level": 0,
            },
            [],
            available_quote=1000,
            config=ProgressiveSwingConfig(),
        )

        self.assertIsNone(decision)

    def test_close_uses_swing_basis_and_can_reacquire_more_asset(self):
        swing = {
            "origin_side": "sell",
            "trading_objective": "accumulate_asset",
            "asset_symbol": "NEAR",
            "quote_symbol": "USDT",
            "status": "open",
        }
        executions = [{"side": "sell", "quantity": 100, "price": 5, "fee_amount": 0, "fee_asset": "USDT"}]
        economics = calculate_swing_economics(swing, executions, current_price=4.5)

        plan = plan_profitable_close(
            swing,
            economics,
            current_price=4.5,
            available_quote_quantity=1000,
            config=ProgressiveSwingConfig(close_profit_pct=5, estimated_fee_rate=0),
        )

        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["side"], "buy")
        self.assertAlmostEqual(plan["quantity"], 500 / 4.5)
        self.assertEqual(plan["quantity_basis"], "reusable_quote")
        self.assertEqual(plan["profit_threshold_basis"], "gross_price_move")

    def test_partial_accumulate_asset_close_reuses_only_unspent_quote(self):
        swing = {
            "origin_side": "sell",
            "trading_objective": "accumulate_asset",
            "asset_symbol": "NEAR",
            "quote_symbol": "USDT",
            "status": "partially_closed",
        }
        executions = [
            {"side": "sell", "quantity": 100, "price": 5},
            {"side": "buy", "quantity": 50, "price": 4.5},
        ]
        economics = calculate_swing_economics(swing, executions, current_price=4.5)

        plan = plan_profitable_close(
            swing,
            economics,
            current_price=4.5,
            available_quote_quantity=1000,
            config=ProgressiveSwingConfig(close_profit_pct=5, estimated_fee_rate=0),
        )

        self.assertAlmostEqual(plan["quantity"], (500 - 225) / 4.5)


class SpotStrategyCampaignTests(unittest.TestCase):
    def transition(
        self,
        previous: dict | None,
        side: str,
        level: int,
        tick: int,
    ) -> dict:
        return transition_spot_strategy_campaign(
            previous,
            opportunity=side,
            signal_level=level,
            signal_at_ms=tick,
            new_campaign_id=f"campaign-{tick}",
        )

    @staticmethod
    def complete(campaign: dict, level: int) -> dict:
        return {
            **campaign,
            "highest_completed_level": max(
                int(campaign.get("highest_completed_level") or 0),
                level,
            ),
        }

    @staticmethod
    def opening(
        campaign: dict,
        side: str,
        level: int,
        *,
        current_price: float = 10,
    ) -> dict | None:
        return plan_spot_strategy_action(
            {
                "opportunity": side,
                "level": level,
                "strategy_eligible": True,
                "trading_objective": "accumulate_cash",
                "base_tranche_pct": level * 10,
                "base_tranches_pct": [10, 20, 30, 40],
                "final_tranche_pct": level * 10,
                "current_price": current_price,
            },
            {
                "target_quantity": 100,
                "minimum_holding_pct": 0,
                "immediately_sellable_quantity": 100,
                "market_price": 10,
            },
            campaign,
            [],
            available_quote=10_000,
            cleanup_config=WaiterCleanupConfig(enabled=False),
        )

    def test_sell_l1_hold_sell_l1_does_not_reopen_l1(self):
        campaign = self.complete(self.transition(None, "sell", 1, 1), 1)
        campaign_id = campaign["campaign_id"]
        campaign = self.transition(campaign, "hold", 0, 2)
        campaign = self.transition(campaign, "sell", 1, 3)

        self.assertEqual(campaign["campaign_id"], campaign_id)
        self.assertEqual(campaign["highest_completed_level"], 1)
        self.assertIsNone(self.opening(campaign, "sell", 1))

    def test_sell_l1_hold_sell_l2_allows_l2(self):
        campaign = self.complete(self.transition(None, "sell", 1, 1), 1)
        campaign = self.transition(campaign, "hold", 0, 2)
        campaign = self.transition(campaign, "sell", 2, 3)

        decision = self.opening(campaign, "sell", 2)

        self.assertEqual(decision["action_type"], "open")
        self.assertEqual(decision["signal_level"], 2)

    def test_sell_l2_hold_sell_l1_does_not_open(self):
        campaign = self.complete(self.transition(None, "sell", 2, 1), 2)
        campaign = self.transition(campaign, "hold", 0, 2)
        campaign = self.transition(campaign, "sell", 1, 3)

        self.assertIsNone(self.opening(campaign, "sell", 1))

    def test_sell_l2_hold_sell_l3_allows_l3(self):
        campaign = self.complete(self.transition(None, "sell", 2, 1), 2)
        campaign = self.transition(campaign, "hold", 0, 2)
        campaign = self.transition(campaign, "sell", 3, 3)

        decision = self.opening(campaign, "sell", 3)

        self.assertEqual(decision["action_type"], "open")
        self.assertEqual(decision["signal_level"], 3)

    def test_higher_sell_level_waits_until_price_improves(self):
        campaign = {
            **self.complete(self.transition(None, "sell", 3, 1), 3),
            "last_opening_price": 10.5,
        }
        campaign = self.transition(campaign, "sell", 4, 2)

        equal_price = self.opening(campaign, "sell", 4, current_price=10.5)
        lower_price = self.opening(campaign, "sell", 4, current_price=10.4)
        improved = self.opening(campaign, "sell", 4, current_price=10.6)

        self.assertEqual(equal_price["action_type"], "hold")
        self.assertEqual(
            equal_price["reason"]["hold_reason"],
            "sell_level_price_not_improved",
        )
        self.assertEqual(lower_price["action_type"], "hold")
        self.assertEqual(improved["action_type"], "open")
        self.assertEqual(
            improved["reason"]["minimum_opening_price_exclusive"],
            10.5,
        )

    def test_opposite_campaign_resets_sell_opening_price_guard(self):
        sell = {
            **self.complete(self.transition(None, "sell", 2, 1), 2),
            "last_opening_price": 10.5,
        }
        buy = self.transition(sell, "buy", 1, 2)
        next_sell = self.transition(buy, "sell", 1, 3)

        self.assertIsNone(buy["last_opening_price"])
        self.assertIsNone(next_sell["last_opening_price"])
        self.assertEqual(
            self.opening(next_sell, "sell", 1, current_price=9)["action_type"],
            "open",
        )

    def test_direct_sell_jumps_use_all_missing_tranches(self):
        expected = (
            (0, 2, 30, 15),
            (0, 4, 100, 50),
            (1, 4, 90, 45),
            (2, 4, 70, 35),
        )
        for completed_level, reached_level, allocation_pct, quantity in expected:
            with self.subTest(completed_level=completed_level, reached_level=reached_level):
                campaign = {
                    **self.transition(None, "sell", reached_level, 1),
                    "highest_completed_level": completed_level,
                }

                decision = self.opening(campaign, "sell", reached_level)

                self.assertEqual(decision["reason"]["level_allocation_pct"], allocation_pct)
                self.assertEqual(decision["requested_quantity"], quantity)

    def test_opposite_actionable_signal_starts_new_campaign(self):
        sell = self.complete(self.transition(None, "sell", 1, 1), 1)
        held = self.transition(sell, "hold", 0, 2)
        buy = self.transition(held, "buy", 1, 3)

        self.assertNotEqual(buy["campaign_id"], sell["campaign_id"])
        self.assertEqual(buy["active_side"], "buy")
        self.assertEqual(buy["highest_completed_level"], 0)
        decision = self.opening(buy, "buy", 1)
        self.assertEqual(decision["action_type"], "campaign_only")

    def test_accumulation_cycle_progress_is_independent_of_bargain_direction(self):
        accumulation = transition_spot_accumulation_ladder(
            None,
            rolling_change_pct=-11,
            accumulation_level=1,
            signal_at_ms=1,
            current_price=100,
            new_cycle_id="accumulation-1",
        )
        accumulation["accumulation_highest_completed_level"] = 1
        bargain_sell = self.transition(accumulation, "sell", 2, 2)

        self.assertEqual(bargain_sell["active_side"], "sell")
        self.assertTrue(bargain_sell["accumulation_active"])
        self.assertEqual(bargain_sell["accumulation_campaign_id"], "accumulation-1")
        self.assertEqual(bargain_sell["accumulation_highest_completed_level"], 1)

        recovered = transition_spot_accumulation_ladder(
            bargain_sell,
            rolling_change_pct=-4,
            accumulation_level=0,
            signal_at_ms=3,
            current_price=110,
            new_cycle_id="unused",
        )
        rearmed = transition_spot_accumulation_ladder(
            recovered,
            rolling_change_pct=-4,
            accumulation_level=0,
            signal_at_ms=3 + 12 * 60 * 60 * 1000,
            current_price=110,
            new_cycle_id="unused",
        )
        next_drop = transition_spot_accumulation_ladder(
            rearmed,
            rolling_change_pct=-11,
            accumulation_level=1,
            signal_at_ms=4 + 12 * 60 * 60 * 1000,
            current_price=95,
            new_cycle_id="accumulation-2",
        )

        self.assertTrue(recovered["accumulation_active"])
        self.assertFalse(rearmed["accumulation_active"])
        self.assertEqual(next_drop["accumulation_campaign_id"], "accumulation-2")
        self.assertEqual(next_drop["accumulation_highest_completed_level"], 0)

    def test_sell_l1_is_available_after_buy_campaign_resets_sell(self):
        sell = self.complete(self.transition(None, "sell", 3, 1), 3)
        buy = self.complete(self.transition(sell, "buy", 1, 2), 1)
        next_sell = self.transition(buy, "sell", 1, 3)

        self.assertNotEqual(next_sell["campaign_id"], sell["campaign_id"])
        self.assertEqual(next_sell["active_side"], "sell")
        self.assertEqual(next_sell["highest_completed_level"], 0)
        self.assertEqual(self.opening(next_sell, "sell", 1)["action_type"], "open")

    def test_hold_before_any_actionable_signal_has_no_campaign(self):
        campaign = self.transition(None, "hold", 0, 1)

        self.assertIsNone(campaign["campaign_id"])
        self.assertIsNone(campaign["active_side"])
        self.assertEqual(campaign["highest_completed_level"], 0)
        self.assertEqual(campaign["last_signal_side"], "hold")

    def test_multiple_holds_preserve_campaign_progress(self):
        campaign = self.complete(self.transition(None, "sell", 2, 1), 2)
        identity = campaign["campaign_id"]
        campaign = self.transition(campaign, "hold", 0, 2)
        campaign = self.transition(campaign, "hold", 0, 3)

        self.assertEqual(campaign["campaign_id"], identity)
        self.assertEqual(campaign["active_side"], "sell")
        self.assertEqual(campaign["highest_completed_level"], 2)
        self.assertEqual(campaign["last_signal_side"], "hold")
        self.assertEqual(campaign["last_signal_at_ms"], 3)

    def test_campaigns_are_independent_per_asset(self):
        near = self.complete(self.transition(None, "sell", 2, 1), 2)
        xrp = self.complete(self.transition(None, "buy", 1, 2), 1)
        near = self.transition(near, "hold", 0, 3)

        self.assertEqual(near["active_side"], "sell")
        self.assertEqual(near["highest_completed_level"], 2)
        self.assertEqual(xrp["active_side"], "buy")
        self.assertEqual(xrp["highest_completed_level"], 1)

    def test_persisted_campaign_survives_restart_and_blocks_duplicate_l1(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            opened = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                opportunity="sell",
                signal_level=1,
                signal_at_ms=1,
                path=db_path,
            )
            complete_spot_strategy_campaign_level(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                campaign_id=opened["campaign_id"],
                signal_level=1,
                path=db_path,
            )

            bootstrap_runtime_db(db_path)
            held = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                opportunity="hold",
                signal_level=0,
                signal_at_ms=2,
                path=db_path,
            )
            resumed = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                opportunity="sell",
                signal_level=1,
                signal_at_ms=3,
                path=db_path,
            )
            persisted = load_spot_strategy_campaign("NEAR", path=db_path)

            self.assertEqual(held["campaign_id"], opened["campaign_id"])
            self.assertEqual(resumed["campaign_id"], opened["campaign_id"])
            self.assertEqual(resumed["highest_completed_level"], 1)
            self.assertEqual(persisted, resumed)
            self.assertIsNone(self.opening(resumed, "sell", 1))

    def test_completed_action_repairs_campaign_progress_before_lower_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            campaign = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                opportunity="sell",
                signal_level=4,
                signal_at_ms=1,
                path=db_path,
            )
            action = ensure_spot_strategy_action(
                {
                    "action_key": f"open:{campaign['campaign_id']}:level:4",
                    "account_key": "manual_spot",
                    "asset_symbol": "TIA",
                    "quote_symbol": "USDT",
                    "campaign_id": campaign["campaign_id"],
                    "action_type": "open",
                    "side": "sell",
                    "signal_level": 4,
                    "swing_id": "swing-tia-l4",
                    "requested_quantity": 10,
                    "reason": {},
                },
                path=db_path,
            )
            update_spot_strategy_action(
                action["action_key"],
                {"status": "completed", "completed_at_ms": 2},
                path=db_path,
            )

            repaired = reconcile_spot_strategy_campaign_progress(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                campaign_id=campaign["campaign_id"],
                path=db_path,
            )
            lower_signal = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                opportunity="sell",
                signal_level=2,
                signal_at_ms=3,
                path=db_path,
            )

            self.assertEqual(repaired["highest_completed_level"], 4)
            self.assertEqual(lower_signal["highest_completed_level"], 4)
            self.assertIsNone(self.opening(lower_signal, "sell", 2))

    def test_completed_action_repairs_last_opening_price_from_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            campaign = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                opportunity="sell",
                signal_level=2,
                signal_at_ms=1,
                path=db_path,
            )
            intent = create_spot_order_intent(
                {
                    "intent_id": "filled-l2",
                    "client_order_id": "filled-l2",
                    "account_key": "manual_spot",
                    "venue": "binance",
                    "symbol": "TIAUSDT",
                    "asset_symbol": "TIA",
                    "quote_symbol": "USDT",
                    "side": "sell",
                    "requested_quantity": 10,
                    "estimated_price": 0.5,
                    "estimated_quote_value": 5,
                    "source": "strategy",
                    "reason": {"action_type": "open"},
                },
                path=db_path,
            )
            update_spot_order_intent(
                intent["intent_id"],
                {"status": "filled", "executed_quantity": 10, "average_price": 0.51},
                path=db_path,
            )
            action = ensure_spot_strategy_action(
                {
                    "action_key": f"open:{campaign['campaign_id']}:level:2",
                    "account_key": "manual_spot",
                    "asset_symbol": "TIA",
                    "quote_symbol": "USDT",
                    "campaign_id": campaign["campaign_id"],
                    "action_type": "open",
                    "side": "sell",
                    "signal_level": 2,
                    "swing_id": "swing-tia-l2",
                    "requested_quantity": 10,
                    "reason": {},
                },
                path=db_path,
            )
            update_spot_strategy_action(
                action["action_key"],
                {
                    "intent_id": intent["intent_id"],
                    "status": "completed",
                    "completed_at_ms": 2,
                },
                path=db_path,
            )

            repaired = reconcile_spot_strategy_campaign_progress(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                campaign_id=campaign["campaign_id"],
                path=db_path,
            )

            self.assertEqual(repaired["highest_completed_level"], 2)
            self.assertEqual(repaired["last_opening_price"], 0.51)

    def test_completed_accumulation_repairs_last_opening_price_from_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            campaign = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                opportunity="buy",
                signal_level=2,
                signal_at_ms=1,
                path=db_path,
            )
            campaign = sync_spot_accumulation_ladder(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                rolling_change_pct=-4,
                accumulation_level=2,
                signal_at_ms=1,
                current_price=0.5,
                path=db_path,
            )
            intent = create_spot_order_intent(
                {
                    "intent_id": "filled-buy-l2",
                    "client_order_id": "filled-buy-l2",
                    "account_key": "manual_spot",
                    "venue": "binance",
                    "symbol": "TIAUSDT",
                    "asset_symbol": "TIA",
                    "quote_symbol": "USDT",
                    "side": "buy",
                    "requested_quantity": 10,
                    "estimated_price": 0.5,
                    "estimated_quote_value": 5,
                    "source": "strategy",
                    "reason": {"action_type": "accumulate_asset"},
                },
                path=db_path,
            )
            update_spot_order_intent(
                intent["intent_id"],
                {"status": "filled", "executed_quantity": 10, "average_price": 0.49},
                path=db_path,
            )
            action = ensure_spot_strategy_action(
                {
                    "action_key": f"accumulate_asset:{campaign['accumulation_campaign_id']}:level:2",
                    "account_key": "manual_spot",
                    "asset_symbol": "TIA",
                    "quote_symbol": "USDT",
                    "campaign_id": campaign["accumulation_campaign_id"],
                    "action_type": "accumulate_asset",
                    "side": "buy",
                    "signal_level": 2,
                    "swing_id": None,
                    "requested_quantity": 10,
                    "reason": {},
                },
                path=db_path,
            )
            update_spot_strategy_action(
                action["action_key"],
                {
                    "intent_id": intent["intent_id"],
                    "status": "completed",
                    "completed_at_ms": 2,
                },
                path=db_path,
            )

            repaired = reconcile_spot_accumulation_ladder_progress(
                account_key="manual_spot",
                asset_symbol="TIA",
                quote_symbol="USDT",
                campaign_id=campaign["accumulation_campaign_id"],
                path=db_path,
            )

            self.assertEqual(repaired["highest_completed_level"], 0)
            self.assertEqual(repaired["accumulation_highest_completed_level"], 2)
            self.assertEqual(repaired["last_accumulation_opening_price"], 0.49)

    def test_campaign_capacity_and_consumption_survive_restart_idempotently(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            opened = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                opportunity="sell",
                signal_level=1,
                signal_at_ms=1,
                path=db_path,
            )
            snapshot = initialize_sell_campaign_capacity(
                opened,
                {
                    "target_quantity": 1000,
                    "minimum_holding_pct": 60,
                    "policy_sellable_quantity": 400,
                },
            )
            persisted = initialize_spot_strategy_campaign_capacity(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                campaign_id=opened["campaign_id"],
                snapshot=snapshot,
                path=db_path,
            )
            ensure_spot_strategy_action(
                {
                    "action_key": "open:restart-safe:level:1",
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "campaign_id": opened["campaign_id"],
                    "action_type": "open",
                    "side": "sell",
                    "signal_level": 1,
                    "swing_id": None,
                    "requested_quantity": 20,
                    "reason": {},
                },
                path=db_path,
            )
            for _ in range(2):
                complete_spot_strategy_campaign_level(
                    account_key="manual_spot",
                    asset_symbol="NEAR",
                    quote_symbol="USDT",
                    campaign_id=opened["campaign_id"],
                    signal_level=1,
                    consumed_quantity=20,
                    opening_price=5,
                    action_key="open:restart-safe:level:1",
                    path=db_path,
                )

            bootstrap_runtime_db(db_path)
            resumed = load_spot_strategy_campaign("NEAR", path=db_path)

            self.assertEqual(persisted["campaign_capacity_quantity"], 200)
            self.assertEqual(resumed["campaign_start_policy_sellable_reference"], 400)
            self.assertEqual(resumed["campaign_capacity_quantity"], 200)
            self.assertEqual(resumed["campaign_consumed_quantity"], 20)
            self.assertEqual(resumed["highest_completed_level"], 1)
            self.assertEqual(resumed["last_opening_price"], 5)

    def test_campaign_migration_preserves_existing_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            with closing(sqlite3.connect(db_path)) as connection:
                connection.executescript(
                    """
                    CREATE TABLE spot_strategy_campaigns (
                        account_key TEXT NOT NULL,
                        asset_symbol TEXT NOT NULL,
                        quote_symbol TEXT NOT NULL,
                        campaign_id TEXT,
                        active_side TEXT,
                        highest_completed_level INTEGER NOT NULL DEFAULT 0,
                        last_signal_level INTEGER NOT NULL DEFAULT 0,
                        last_signal_at_ms INTEGER,
                        created_at_ms INTEGER NOT NULL,
                        updated_at_ms INTEGER NOT NULL,
                        PRIMARY KEY (account_key, asset_symbol, quote_symbol)
                    );
                    INSERT INTO spot_strategy_campaigns VALUES (
                        'manual_spot', 'NEAR', 'USDT', 'legacy-sell', 'sell', 2, 2, 1, 1, 1
                    );
                    """
                )

            bootstrap_runtime_db(db_path)
            migrated = load_spot_strategy_campaign("NEAR", path=db_path)
            held = sync_spot_strategy_campaign(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                opportunity="hold",
                signal_level=0,
                signal_at_ms=2,
                path=db_path,
            )

            self.assertIsNone(migrated["last_signal_side"])
            self.assertEqual(held["campaign_id"], "legacy-sell")
            self.assertEqual(held["active_side"], "sell")
            self.assertEqual(held["highest_completed_level"], 2)
            self.assertEqual(held["last_signal_side"], "hold")

    def test_action_migration_preserves_historical_open_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            action = ensure_spot_strategy_action(
                {
                    "action_key": "open:legacy-campaign:level:1",
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "campaign_id": "legacy-campaign",
                    "action_type": "open",
                    "side": "sell",
                    "signal_level": 1,
                    "swing_id": "legacy-swing",
                    "requested_quantity": 10,
                    "reason": {"action_type": "open"},
                },
                path=db_path,
            )
            complete_spot_strategy_campaign_level(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                campaign_id="legacy-campaign",
                signal_level=1,
                consumed_quantity=10,
                action_key=action["action_key"],
                path=db_path,
            )
            with closing(sqlite3.connect(db_path)) as connection:
                connection.executescript(
                    """
                    DROP TABLE spot_accumulation_target_ratchets;
                    ALTER TABLE spot_strategy_actions RENAME TO spot_strategy_actions_v15;
                    CREATE TABLE spot_strategy_actions (
                        action_key TEXT PRIMARY KEY,
                        account_key TEXT NOT NULL,
                        asset_symbol TEXT NOT NULL,
                        quote_symbol TEXT NOT NULL DEFAULT 'USDT',
                        campaign_id TEXT,
                        action_type TEXT NOT NULL CHECK (action_type IN ('open', 'close')),
                        side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
                        signal_level INTEGER,
                        swing_id TEXT NOT NULL,
                        intent_id TEXT,
                        status TEXT NOT NULL CHECK (
                            status IN ('planned', 'intent_created', 'executing', 'completed', 'retryable', 'blocked')
                        ),
                        requested_quantity REAL NOT NULL,
                        attempt_count INTEGER NOT NULL DEFAULT 0,
                        reason_json TEXT NOT NULL DEFAULT '{}',
                        error TEXT,
                        created_at_ms INTEGER NOT NULL,
                        updated_at_ms INTEGER NOT NULL,
                        completed_at_ms INTEGER
                    );
                    INSERT INTO spot_strategy_actions SELECT * FROM spot_strategy_actions_v15;
                    DROP TABLE spot_strategy_actions_v15;
                    """
                )

            bootstrap_runtime_db(db_path)
            migrated = list_spot_strategy_actions(path=db_path)
            complete_spot_strategy_campaign_level(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                campaign_id="legacy-campaign",
                signal_level=1,
                consumed_quantity=10,
                action_key=action["action_key"],
                path=db_path,
            )
            nullable_swing = ensure_spot_strategy_action(
                {
                    "action_key": "campaign_only:new-campaign:level:1",
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "campaign_id": "new-campaign",
                    "action_type": "campaign_only",
                    "side": "buy",
                    "signal_level": 1,
                    "swing_id": None,
                    "requested_quantity": 0,
                    "reason": {"action_type": "campaign_only"},
                },
                path=db_path,
            )
            with closing(sqlite3.connect(db_path)) as connection:
                action_fk_targets = {
                    str(row[2])
                    for row in connection.execute(
                        "PRAGMA foreign_key_list(spot_strategy_campaign_consumptions)"
                    ).fetchall()
                    if str(row[3]) == "action_key"
                }
                consumption_count = connection.execute(
                    "SELECT COUNT(*) FROM spot_strategy_campaign_consumptions"
                ).fetchone()[0]
                foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()

            self.assertEqual(migrated[0]["action_key"], action["action_key"])
            self.assertEqual(migrated[0]["swing_id"], "legacy-swing")
            self.assertIsNone(nullable_swing["swing_id"])
            self.assertEqual(action_fk_targets, {"spot_strategy_actions"})
            self.assertEqual(consumption_count, 1)
            self.assertEqual(foreign_key_errors, [])

    def test_bootstrap_repairs_stale_campaign_consumption_foreign_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "runtime.sqlite3"
            bootstrap_runtime_db(db_path)
            action = ensure_spot_strategy_action(
                {
                    "action_key": "open:stale-fk-campaign:level:1",
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "campaign_id": "stale-fk-campaign",
                    "action_type": "open",
                    "side": "sell",
                    "signal_level": 1,
                    "swing_id": "stale-fk-swing",
                    "requested_quantity": 10,
                    "reason": {"action_type": "open"},
                },
                path=db_path,
            )
            complete_spot_strategy_campaign_level(
                account_key="manual_spot",
                asset_symbol="NEAR",
                quote_symbol="USDT",
                campaign_id="stale-fk-campaign",
                signal_level=1,
                consumed_quantity=10,
                action_key=action["action_key"],
                path=db_path,
            )
            with closing(sqlite3.connect(db_path)) as connection:
                action_table_sql = connection.execute(
                    "SELECT sql FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'spot_strategy_actions'"
                ).fetchone()[0]
                connection.execute(
                    "ALTER TABLE spot_strategy_actions RENAME TO spot_strategy_actions_legacy"
                )
                connection.execute(action_table_sql)
                connection.execute(
                    "INSERT INTO spot_strategy_actions "
                    "SELECT * FROM spot_strategy_actions_legacy"
                )
                connection.execute("DROP TABLE spot_strategy_actions_legacy")
                stale_fk_target = connection.execute(
                    "PRAGMA foreign_key_list(spot_strategy_campaign_consumptions)"
                ).fetchone()[2]
                connection.commit()

            self.assertEqual(stale_fk_target, "spot_strategy_actions_legacy")

            bootstrap_runtime_db(db_path)

            with closing(sqlite3.connect(db_path)) as connection:
                repaired_fk_target = connection.execute(
                    "PRAGMA foreign_key_list(spot_strategy_campaign_consumptions)"
                ).fetchone()[2]
                consumption_count = connection.execute(
                    "SELECT COUNT(*) FROM spot_strategy_campaign_consumptions"
                ).fetchone()[0]
                foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()

            self.assertEqual(repaired_fk_target, "spot_strategy_actions")
            self.assertEqual(consumption_count, 1)
            self.assertEqual(foreign_key_errors, [])


class RecordingProgressiveExecutor(ProgressiveSpotSwingExecutor):
    def _execute_action(self, action):
        self.executed_action_types = getattr(self, "executed_action_types", [])
        self.executed_action_types.append(action["action_type"])
        self.executed_actions = getattr(self, "executed_actions", [])
        self.executed_actions.append(
            (
                action["asset_symbol"],
                action["action_type"],
                (action.get("reason") or {}).get("close_reason"),
            )
        )
        updated = update_spot_strategy_action(
            action["action_key"],
            {"status": "completed", "completed_at_ms": action["updated_at_ms"]},
            path=self.db_path,
        ) or action
        if action["action_type"] == "open":
            complete_spot_strategy_campaign_level(
                account_key=action["account_key"],
                asset_symbol=action["asset_symbol"],
                quote_symbol=action["quote_symbol"],
                campaign_id=action["campaign_id"],
                signal_level=action["signal_level"],
                consumed_quantity=action["requested_quantity"],
                action_key=action["action_key"],
                path=self.db_path,
            )
        elif action["action_type"] == "accumulate_asset":
            complete_spot_accumulation_ladder_level(
                account_key=action["account_key"],
                asset_symbol=action["asset_symbol"],
                quote_symbol=action["quote_symbol"],
                campaign_id=action["campaign_id"],
                signal_level=action["signal_level"],
                path=self.db_path,
            )
        return updated


class BlockingFirstProgressiveExecutor(RecordingProgressiveExecutor):
    def _execute_action(self, action):
        if action["swing_id"] == "swing-dust":
            return update_spot_strategy_action(
                action["action_key"],
                {
                    "status": "blocked",
                    "error": "Spot order quantity rounds to zero under the Binance step size.",
                },
                path=self.db_path,
            ) or action
        return super()._execute_action(action)


class DeferringOrderExecutor:
    def __init__(self) -> None:
        self.preflight_calls = 0

    def preflight_strategy_candidate(self, **_kwargs) -> None:
        self.preflight_calls += 1
        raise SpotOrderValidationError(
            "Estimated order value is below Binance minimum $5."
        )


class ProgressiveSwingPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "runtime.sqlite3"
        bootstrap_runtime_db(self.db_path)
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_cash",
            },
            path=self.db_path,
        )

    def signal(self, level: int, tranche: float) -> dict:
        return {
            "account_key": "manual_spot",
            "asset_symbol": "NEAR",
            "quote_symbol": "USDT",
            "opportunity": "sell",
            "level": level,
            "strategy_eligible": True,
            "trading_objective": "accumulate_cash",
            "current_price": 5,
            "reference_price": 4.5,
            "rolling_change_pct": 11.1,
            "base_tranche_pct": tranche,
            "base_tranches_pct": [10, 20, 30, 40],
            "accumulation_tranches_pct": [1, 3, 5, 10],
            "final_tranche_pct": tranche,
            "evaluated_at_ms": 1_800_000_000_000,
        }

    def portfolio(self):
        return (
            {
                "holdings": [
                    {
                        "asset_symbol": "NEAR",
                        "quote_symbol": "USDT",
                        "target_quantity": 1000,
                        "minimum_holding_pct": 80,
                        "immediately_sellable_quantity": 200,
                        "market_price": 5,
                    }
                ],
                "exchange": {"usdt_free": 1000},
            },
            [],
        )

    def _saved_signal(self, price, at=1_800_000_000_000, objective="accumulate_cash"):
        ticker = evaluate_rolling_24h_opportunity(
            current_price=price, reference_price=5, current_at_ms=at, reference_at_ms=at - 86_400_000,
        )
        return save_spot_signal_snapshot({
            **self.signal(0, 0), **ticker, "evaluated_at_ms": at, "minimum_holding_pct": 80,
            "trading_objective": objective,
            "refresh_seconds": 60,
        }, path=self.db_path)

    def test_intelligence_publishes_only_final_campaign_and_expires(self):
        executor = RecordingProgressiveExecutor(object(), logger=logging.getLogger(), db_path=self.db_path)
        signal = self._saved_signal(5.6)
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            profit, cleanup, allocation = executor.order_signals_for_execution([signal])
            executor.handle_signal(profit)
            executor.handle_signal(cleanup)
            self.assertNotIn("intelligence", load_spot_signal_snapshot("NEAR", path=self.db_path))
            executor.handle_signal(allocation)
        saved = load_spot_signal_snapshot("NEAR", path=self.db_path)
        at = saved["evaluated_at_ms"]
        holding = {**signal, "target_quantity": 1000}
        reading = _asset_intelligence(holding, saved, at + 100)
        self.assertEqual(reading["status"], "ready")
        self.assertEqual(reading["completed"], 4)
        self.assertEqual(reading["last_action"], "open")
        self.assertEqual(reading["next_trigger"], {"kind": "reset"})
        self.assertNotIn("sellable", reading)
        self.assertNotIn("accumulation", reading)
        self.assertEqual(_asset_intelligence(holding, saved, at + 180_000), {
            "status": "stale", "evaluated_at_ms": at,
        })
        self.assertEqual(_asset_intelligence(holding, {**saved, "status": "error"}, at), {"status": "error"})
        self.assertEqual(_asset_intelligence({**holding, "minimum_holding_pct": 100}, saved, at),
                         {"status": "unavailable"})

        for elapsed in (60_000, 120_000):
            self._saved_signal(5, at + elapsed)
            attach_spot_intelligence(signal, {**reading, "verdict": "obsolete"}, path=self.db_path)
            in_progress = load_spot_signal_snapshot("NEAR", path=self.db_path)
            self.assertNotIn("intelligence", in_progress)
            self.assertEqual(_asset_intelligence(holding, in_progress, at + elapsed), reading)
        self.assertEqual(_asset_intelligence(holding, in_progress, at + 180_000)["status"], "evaluating")

        attach_spot_intelligence(in_progress, {"status": "pending"}, path=self.db_path)
        updated = load_spot_signal_snapshot("NEAR", path=self.db_path)
        self.assertNotIn("last_ready_intelligence", updated)
        self.assertEqual(_asset_intelligence(holding, updated, at + 120_000)["status"], "pending")

    def test_intelligence_does_not_carry_a_reading_across_a_policy_change(self):
        signal = self._saved_signal(5.6)
        attach_spot_intelligence(signal, {"status": "ready", "verdict": "open"}, path=self.db_path)
        at = signal["evaluated_at_ms"] + 60_000
        changed = self._saved_signal(5, at, objective="accumulate_asset")
        holding = {**changed, "target_quantity": 1000}
        self.assertNotIn("last_ready_intelligence", changed)
        self.assertEqual(_asset_intelligence(holding, changed, at)["status"], "evaluating")

    def test_intelligence_counts_only_free_slots_and_respects_policy_gate(self):
        executor = RecordingProgressiveExecutor(object(), logger=logging.getLogger(), db_path=self.db_path)
        signal = self._saved_signal(5)
        review = {"campaign": {"active_side": None}, "open": 6, "plan": {}}
        reading = executor._intelligence(signal, review)
        self.assertEqual(reading["free_slots"], 5)
        self.assertEqual(reading["verdict"], "watch_sale")
        review["open"] = 11
        self.assertEqual(executor._intelligence(signal, review)["verdict"], "slots_full")
        review["plan"]["block"] = "not_sellable"
        signal.update(strategy_eligible=False, eligibility_reason="fully_protected")
        paused = executor._intelligence(signal, review)
        self.assertEqual(paused["verdict"], "fully_protected")
        self.assertIsNone(paused["next_trigger"])

    def test_intelligence_does_not_invent_a_campaign_or_treat_unknown_balances_as_zero(self):
        executor = RecordingProgressiveExecutor(object(), logger=logging.getLogger(), db_path=self.db_path)
        signal = self._saved_signal(5)
        portfolio, warnings = self.portfolio()
        portfolio["holdings"][0].update(sale_block="balance_unverified", immediately_sellable_quantity=0)
        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, warnings)):
            executor.handle_signal(signal)
        reading = load_spot_signal_snapshot("NEAR", path=self.db_path)["intelligence"]
        self.assertIsNone(reading["campaign_side"])
        self.assertIsNone(reading["next_trigger"])
        self.assertEqual(reading["verdict"], "balance_unverified")

    def test_buy_campaign_does_not_consume_sell_or_dip_levels(self):
        executor = RecordingProgressiveExecutor(object(), logger=logging.getLogger(), db_path=self.db_path)
        signal = self._saved_signal(4.67, objective="accumulate_asset")
        signal["accumulation_levels_pct"] = [10, 15, 20, 30]
        signal["accumulation_level"] = 0
        portfolio, warnings = self.portfolio()
        portfolio["holdings"][0]["sale_block"] = "sale_minimum"
        portfolio["summary"] = {"vault_reserve_spendable": 39.25}
        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, warnings)):
            executor.handle_signal(signal)
        reading = load_spot_signal_snapshot("NEAR", path=self.db_path)["intelligence"]
        self.assertEqual(reading["completed"], 4)
        self.assertEqual(reading["next_trigger"], {"kind": "sell", "level": 1, "pct": 2})
        self.assertEqual(reading["verdict"], "watch_dip")
        self.assertEqual(reading["accumulation"]["next"]["dip_pct"], 10)
        self.assertAlmostEqual(reading["accumulation"]["next"]["budget"], 0.3925)

    def test_intelligence_keeps_sell_price_gate_on_next_level(self):
        executor = RecordingProgressiveExecutor(object(), logger=logging.getLogger(), db_path=self.db_path)
        signal = self._saved_signal(5.6)
        campaign = sync_spot_strategy_campaign(
            account_key="manual_spot", asset_symbol="NEAR", quote_symbol="USDT",
            opportunity="sell", signal_level=1, signal_at_ms=signal["evaluated_at_ms"] - 60_000,
            path=self.db_path,
        )
        complete_spot_strategy_campaign_level(
            account_key="manual_spot", asset_symbol="NEAR", quote_symbol="USDT",
            campaign_id=campaign["campaign_id"], signal_level=1, opening_price=6, path=self.db_path,
        )
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            executor.handle_signal(signal)
        reading = load_spot_signal_snapshot("NEAR", path=self.db_path)["intelligence"]
        self.assertEqual(reading["block"], "sell_level_price_not_improved")
        self.assertEqual(reading["verdict"], "sell_level_price_not_improved")
        self.assertEqual(reading["next_trigger"], {"kind": "sell", "level": 2, "pct": 3})
        self.assertEqual(reading["completed"], 1)
        self.assertEqual(reading["sell_above"], 6)
        self.assertEqual(list_spot_strategy_actions(path=self.db_path), [])

    def test_closed_treasury_defers_sales_until_reopened_across_restart(self):
        executor = RecordingProgressiveExecutor(object(), logger=Mock(), db_path=self.db_path)
        executor.set_spot_entries(True, 0)
        executor = RecordingProgressiveExecutor(object(), logger=Mock(), db_path=self.db_path)
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            executor.handle_signal(self.signal(4, 40))
            self.assertEqual(list_spot_strategy_actions(path=self.db_path), [])
            self.assertEqual(list_spot_swings(path=self.db_path), [])
            executor.set_spot_entries(False, 1)
            result = executor.handle_signal(self.signal(4, 40))
            self.assertEqual(result["action_type"], "open")

    def test_direct_l4_sell_jump_persists_one_cumulative_action(self):
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )

        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            result = executor.handle_signal(self.signal(4, 40))

        campaign = load_spot_strategy_campaign("NEAR", path=self.db_path)
        actions = list_spot_strategy_actions(path=self.db_path)
        self.assertEqual(result["action_type"], "open")
        self.assertEqual(result["reason"]["level_allocation_pct"], 100)
        self.assertEqual(result["requested_quantity"], 100)
        self.assertEqual(campaign["highest_completed_level"], 4)
        self.assertEqual(len(actions), 1)
        self.assertTrue(actions[0]["action_key"].endswith(":level:4"))

    def test_closed_treasury_preserves_accumulation_levels(self):
        executor = RecordingProgressiveExecutor(object(), logger=Mock(), db_path=self.db_path)
        executor.set_spot_entries(True, 0)
        self._accumulation_jump(executor)

    def test_direct_l4_accumulation_jump_persists_one_cumulative_action(self):
        self._accumulation_jump()

    def _accumulation_jump(self, paused_executor=None):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )
        portfolio = self.portfolio()[0]
        portfolio["summary"] = {
            "vault_reserve": 1000,
            "vault_reserve_spendable": 100,
        }
        signal = {
            **self.signal(4, 40),
            "opportunity": "buy",
            "trading_objective": "accumulate_asset",
            "accumulation_level": 4,
            "accumulation_tranche_pct": 10,
            "rolling_change_pct": -10,
        }

        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, [])):
            if paused_executor:
                paused_executor.handle_signal(signal)
                self.assertEqual(list_spot_strategy_actions(path=self.db_path), [])
                paused_executor.set_spot_entries(False, 1)
            result = executor.handle_signal(signal)

        campaign = load_spot_strategy_campaign("NEAR", path=self.db_path)
        actions = list_spot_strategy_actions(path=self.db_path)
        self.assertEqual(result["action_type"], "accumulate_asset")
        self.assertEqual(result["reason"]["accumulation_tranche_pct"], 19)
        self.assertEqual(result["reason"]["planned_quote_to_spend"], 19)
        self.assertEqual(campaign["highest_completed_level"], 4)
        self.assertEqual(campaign["accumulation_highest_completed_level"], 4)
        self.assertEqual(len(actions), 2)
        self.assertTrue(all(action["action_key"].endswith(":level:4") for action in actions))

    def test_deferred_accumulation_does_not_persist_order_action_or_swing(self):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )
        order_executor = DeferringOrderExecutor()
        executor = RecordingProgressiveExecutor(
            order_executor,
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
            config=ProgressiveSwingConfig(estimated_fee_rate=0),
        )
        portfolio = self.portfolio()[0]
        portfolio["summary"] = {
            "vault_reserve": 1000,
            "vault_reserve_spendable": 100,
        }
        signal = self._saved_signal(3, objective="accumulate_asset")

        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, [])):
            result = executor.handle_signal(signal)

        actions = list_spot_strategy_actions(path=self.db_path)
        campaign = load_spot_strategy_campaign("NEAR", path=self.db_path)
        self.assertEqual(result["action_type"], "campaign_only")
        self.assertEqual(order_executor.preflight_calls, 1)
        reading = load_spot_signal_snapshot("NEAR", path=self.db_path)["intelligence"]
        self.assertEqual(reading["block"], "order_minimum")
        self.assertEqual(reading["accumulation"]["completed"], 0)
        self.assertEqual(reading["accumulation"]["next"]["budget"], 19)
        self.assertEqual(reading["verdict"], "order_minimum")
        self.assertIsNone(reading["last_action"])
        self.assertEqual([action["action_type"] for action in actions], ["campaign_only"])
        self.assertEqual(list_spot_swings(path=self.db_path), [])
        self.assertEqual(campaign["accumulation_highest_completed_level"], 0)

    def test_completed_accumulation_persists_confirmed_fill_price(self):
        campaign = sync_spot_strategy_campaign(
            account_key="manual_spot",
            asset_symbol="NEAR",
            quote_symbol="USDT",
            opportunity="buy",
            signal_level=2,
            signal_at_ms=1,
            path=self.db_path,
        )
        campaign = sync_spot_accumulation_ladder(
            account_key="manual_spot",
            asset_symbol="NEAR",
            quote_symbol="USDT",
            rolling_change_pct=-4,
            accumulation_level=2,
            signal_at_ms=1,
            current_price=4.9,
            path=self.db_path,
        )
        intent = create_spot_order_intent(
            {
                "intent_id": "accumulation-fill-price",
                "client_order_id": "accumulation-fill-price",
                "account_key": "manual_spot",
                "venue": "binance",
                "symbol": "NEARUSDT",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "side": "buy",
                "requested_quantity": 2,
                "estimated_price": 4.9,
                "estimated_quote_value": 9.8,
                "source": "strategy",
                "reason": {"action_type": "accumulate_asset"},
            },
            path=self.db_path,
        )
        filled_intent = update_spot_order_intent(
            intent["intent_id"],
            {"status": "filled", "executed_quantity": 2, "average_price": 4.85},
            path=self.db_path,
        )
        action = ensure_spot_strategy_action(
            {
                "action_key": f"accumulate_asset:{campaign['accumulation_campaign_id']}:level:2",
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "campaign_id": campaign["accumulation_campaign_id"],
                "action_type": "accumulate_asset",
                "side": "buy",
                "signal_level": 2,
                "swing_id": None,
                "requested_quantity": 2,
                "reason": {},
            },
            path=self.db_path,
        )
        action = update_spot_strategy_action(
            action["action_key"],
            {"intent_id": intent["intent_id"]},
            path=self.db_path,
        )
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )

        executor._complete_action(action)

        completed = load_spot_strategy_campaign("NEAR", path=self.db_path)
        self.assertEqual(completed["highest_completed_level"], 0)
        self.assertEqual(completed["accumulation_highest_completed_level"], 2)
        self.assertEqual(completed["last_accumulation_opening_price"], 4.85)
        self.assertEqual(
            completed["accumulation_last_executed_at_ms"],
            filled_intent["updated_at_ms"],
        )
        self.assertEqual(completed["accumulation_local_low_price"], 4.85)

    def test_action_is_not_marked_completed_before_campaign_progress(self):
        campaign = sync_spot_strategy_campaign(
            account_key="manual_spot",
            asset_symbol="NEAR",
            quote_symbol="USDT",
            opportunity="sell",
            signal_level=4,
            signal_at_ms=1,
            path=self.db_path,
        )
        action = ensure_spot_strategy_action(
            {
                "action_key": f"open:{campaign['campaign_id']}:level:4",
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "campaign_id": campaign["campaign_id"],
                "action_type": "open",
                "side": "sell",
                "signal_level": 4,
                "swing_id": "swing-near-l4",
                "requested_quantity": 10,
                "reason": {},
            },
            path=self.db_path,
        )
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )

        with patch(
            "bot.spot_strategy.complete_spot_strategy_campaign_level",
            side_effect=RuntimeError("campaign write failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "campaign write failed"):
                executor._complete_action(action)

        persisted = next(
            item for item in list_spot_strategy_actions(path=self.db_path)
            if item["action_key"] == action["action_key"]
        )
        self.assertEqual(persisted["status"], "planned")

    def test_previewed_action_is_replanned_before_execution(self):
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        intent = create_spot_order_intent(
            {
                "intent_id": "stale-preview",
                "client_order_id": "stale-preview",
                "symbol": "NEARUSDT",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "side": "buy",
                "requested_quantity": 10,
                "estimated_price": 5,
                "estimated_quote_value": 50,
                "source": "strategy",
                "swing_id": "stale-swing",
                "reason": {"close_profit_pct": 5},
            },
            path=self.db_path,
        )
        action = ensure_spot_strategy_action(
            {
                "action_key": "close:stale-swing:opening-fill",
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "action_type": "close",
                "side": "buy",
                "swing_id": "stale-swing",
                "requested_quantity": 10,
                "reason": {"close_profit_pct": 5},
            },
            path=self.db_path,
        )
        update_spot_strategy_action(
            action["action_key"],
            {"intent_id": intent["intent_id"], "status": "intent_created"},
            path=self.db_path,
        )

        result = executor._reconcile_actions("NEAR", "USDT")

        self.assertIsNone(result)
        persisted_intent = load_spot_order_intent(intent["intent_id"], path=self.db_path)
        persisted_action = next(
            item
            for item in list_spot_strategy_actions(path=self.db_path)
            if item["action_key"] == action["action_key"]
        )
        self.assertEqual(persisted_intent["status"], "failed")
        self.assertEqual(persisted_action["status"], "blocked")

    def test_goal_change_replans_previewed_close_with_current_threshold(self):
        swing_id = "swing-goal-change"
        create_spot_swing(
            {
                "swing_id": swing_id,
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_cash",
                "source": "strategy",
            },
            path=self.db_path,
        )
        append_spot_swing_execution(
            {
                "execution_id": "open-goal-change",
                "swing_id": swing_id,
                "symbol": "NEARUSDT",
                "side": "sell",
                "quantity": 10,
                "price": 10,
                "source": "strategy",
            },
            path=self.db_path,
        )
        intent = create_spot_order_intent(
            {
                "intent_id": "preview-at-five-percent",
                "client_order_id": "preview-at-five-percent",
                "symbol": "NEARUSDT",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "side": "buy",
                "requested_quantity": 10,
                "estimated_price": 9.5,
                "estimated_quote_value": 95,
                "source": "strategy",
                "swing_id": swing_id,
                "reason": {"close_profit_pct": 5},
            },
            path=self.db_path,
        )
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
            config=ProgressiveSwingConfig(close_profit_pct=6),
        )
        action = executor._persist_close_action(
            "NEAR",
            "USDT",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": swing_id,
                "requested_quantity": 10,
                "reason": {"close_profit_pct": 5},
            },
        )
        update_spot_strategy_action(
            action["action_key"],
            {"intent_id": intent["intent_id"], "status": "intent_created"},
            path=self.db_path,
        )
        signal = {
            **self.signal(0, 0),
            "opportunity": "hold",
            "strategy_eligible": True,
            "current_price": 9.3,
        }
        portfolio = self.portfolio()[0]
        portfolio["holdings"][0]["market_price"] = 9.3
        portfolio["summary"] = {
            "vault_reserve": 1000,
            "vault_reserve_available": 100,
            "vault_reserve_spendable": 100,
        }

        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, [])):
            result = executor.handle_signal(signal)

        persisted_intent = load_spot_order_intent(intent["intent_id"], path=self.db_path)
        persisted_action = next(
            item
            for item in list_spot_strategy_actions(path=self.db_path)
            if item["action_key"] == action["action_key"]
        )
        self.assertEqual(persisted_intent["status"], "failed")
        self.assertEqual(persisted_action["status"], "completed")
        self.assertEqual(persisted_action["reason"]["close_profit_pct"], 6)
        self.assertEqual(result["profit_close_batch_swing_ids"], [swing_id])

    def test_active_intent_is_recovered_during_signal_reconciliation(self):
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        action = {"action_key": "close:active", "intent_id": "intent-active"}
        recovered = {"status": "completed"}

        with (
            patch("bot.spot_strategy.list_spot_strategy_actions", return_value=[action]),
            patch(
                "bot.spot_strategy.load_spot_order_intent",
                return_value={"intent_id": "intent-active", "status": "uncertain"},
            ),
            patch.object(executor, "_execute_action", return_value=recovered) as execute,
        ):
            result = executor._reconcile_actions("NEAR", "USDT")

        self.assertIsNone(result)
        execute.assert_called_once_with(action)

    def test_failed_intent_waits_for_fresh_strategy_replan(self):
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        action = {"action_key": "open:old-campaign:level:1", "intent_id": "intent-failed"}

        with (
            patch("bot.spot_strategy.list_spot_strategy_actions", return_value=[action]),
            patch(
                "bot.spot_strategy.load_spot_order_intent",
                return_value={"intent_id": "intent-failed", "status": "failed"},
            ),
            patch.object(executor, "_execute_action") as execute,
        ):
            result = executor._reconcile_actions("NEAR", "USDT")

        self.assertIsNone(result)
        execute.assert_not_called()

    def test_pure_rv_captured_at_sell_and_reused_on_retry(self):
        orders = Mock()
        orders.preflight_strategy_candidate.return_value = None
        executor = RecordingProgressiveExecutor(orders, logger=logging.getLogger(), db_path=self.db_path,
                                               config=ProgressiveSwingConfig(close_profit_pct=5))
        signal = dict(self.signal(1, 10), daily_market={"rv": 4.5, "limit": None, "day": 1})
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            executor.handle_signal(signal)
        ref = list_spot_swings(path=self.db_path)[0]["reference_state"]
        self.assertEqual(ref["initial_goal"], 6.75)
        self.assertEqual(orders.preflight_strategy_candidate.call_args.kwargs["initial_goal"], 6.75)
        signal["daily_market"]["rv"] = 1
        decision = dict(action_type="open", side="sell", signal_level=1, requested_quantity=10)
        executor._defer_untradeable_candidate(asset="NEAR", quote="USDT", signal=signal,
                                             campaign=ref, decision=decision)
        self.assertEqual(orders.preflight_strategy_candidate.call_args.kwargs["initial_goal"], 6.75)

    def test_each_new_level_creates_one_independent_swing(self):
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            executor.handle_signal(self.signal(1, 10))
            executor.handle_signal(self.signal(1, 10))
            executor.handle_signal(self.signal(2, 20))

        swings = list_spot_swings(path=self.db_path)
        actions = list_spot_strategy_actions(path=self.db_path)
        self.assertEqual(len(swings), 2)
        self.assertEqual({action["signal_level"] for action in actions}, {1, 2})
        self.assertEqual({swing["swing_id"] for swing in swings}, {action["swing_id"] for action in actions})

    def test_unfilled_strategy_swing_is_not_an_active_bargain(self):
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            executor.handle_signal(self.signal(1, 10))

        self.assertEqual(len(list_spot_swings(path=self.db_path)), 1)
        self.assertEqual(
            list_spot_swings(materialized_only=True, path=self.db_path),
            [],
        )
        self.assertEqual(executor._swing_states("NEAR", "USDT"), [])

    def test_target_ratchet_is_applied_exactly_once(self):
        swing_id = "swing-ratchet"
        create_spot_swing(
            {
                "swing_id": swing_id,
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "origin_side": "sell",
                "trading_objective": "accumulate_asset",
                "source": "strategy",
            },
            path=self.db_path,
        )
        for execution_id, side, quantity, price in (
            ("open", "sell", 100, 5),
            ("close", "buy", 105, 4.7),
        ):
            append_spot_swing_execution(
                {
                    "execution_id": execution_id,
                    "swing_id": swing_id,
                    "symbol": "NEARUSDT",
                    "side": side,
                    "quantity": quantity,
                    "price": price,
                    "source": "strategy",
                    "executed_at_ms": 1 if side == "sell" else 2,
                },
                path=self.db_path,
            )

        first = apply_spot_swing_target_ratchet(swing_id, path=self.db_path)
        second = apply_spot_swing_target_ratchet(swing_id, path=self.db_path)
        policy = list_portfolio_asset_policies(path=self.db_path)[0]

        self.assertEqual(first["applied_gain_quantity"], 5)
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(policy["target_quantity"], 1005)

    def test_accumulation_target_ratchet_uses_net_fill_and_is_idempotent(self):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )
        action = ensure_spot_strategy_action(
            {
                "action_key": "accumulate_asset:NEAR:campaign-buy:level:1",
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "campaign_id": "campaign-buy",
                "action_type": "accumulate_asset",
                "side": "buy",
                "signal_level": 1,
                "swing_id": None,
                "requested_quantity": 50,
                "reason": {"action_type": "accumulate_asset"},
            },
            path=self.db_path,
        )
        update_spot_strategy_action(
            action["action_key"],
            {"intent_id": "intent-accumulation"},
            path=self.db_path,
        )

        first = apply_spot_accumulation_target_ratchet(
            action["action_key"],
            intent_id="intent-accumulation",
            net_acquired_quantity=49.95,
            deployed_quote_quantity=100,
            average_price=2,
            fee_amount=0.05,
            fee_asset="NEAR",
            path=self.db_path,
        )
        second = apply_spot_accumulation_target_ratchet(
            action["action_key"],
            intent_id="intent-accumulation",
            net_acquired_quantity=49.95,
            deployed_quote_quantity=100,
            average_price=2,
            fee_amount=0.05,
            fee_asset="NEAR",
            path=self.db_path,
        )

        policy = list_portfolio_asset_policies(path=self.db_path)[0]
        self.assertEqual(first["applied_gain_quantity"], 49.95)
        self.assertTrue(second["idempotent_replay"])
        self.assertAlmostEqual(policy["target_quantity"], 1049.95)
        self.assertEqual(len(list_spot_accumulation_target_ratchets(path=self.db_path)), 1)

    def test_cash_buy_campaign_levels_are_consumed_without_order_or_swing(self):
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        buy = {
            **self.signal(1, 10),
            "opportunity": "buy",
            "current_price": 4,
            "rolling_change_pct": -10,
        }
        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            first = executor.handle_signal(buy)
            repeated = executor.handle_signal(buy)
            second = executor.handle_signal({**buy, "level": 2, "final_tranche_pct": 20})

        campaign = load_spot_strategy_campaign("NEAR", path=self.db_path)
        actions = list_spot_strategy_actions(path=self.db_path)
        self.assertEqual(first["action_type"], "campaign_only")
        self.assertIsNone(repeated)
        self.assertEqual(second["action_type"], "campaign_only")
        self.assertEqual(campaign["highest_completed_level"], 2)
        self.assertEqual(list_spot_swings(path=self.db_path), [])
        self.assertEqual(len(actions), 2)

    def test_asset_buy_levels_create_accumulations_but_no_swings(self):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "target_quantity": 1000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_asset",
            },
            path=self.db_path,
        )
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
            config=ProgressiveSwingConfig(
                estimated_fee_rate=0,
            ),
        )
        buy = {
            **self.signal(1, 10),
            "opportunity": "buy",
            "trading_objective": "accumulate_asset",
            "current_price": 4,
            "rolling_change_pct": -10,
        }
        portfolio = self.portfolio()[0]
        portfolio["summary"] = {"vault_reserve": 1000, "vault_reserve_available": 100}
        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, [])):
            first = executor.handle_signal(buy)
            repeated = executor.handle_signal(buy)
            second = executor.handle_signal({**buy, "level": 2, "final_tranche_pct": 20})

        self.assertEqual(first["action_type"], "accumulate_asset")
        self.assertIsNone(repeated)
        self.assertEqual(second["action_type"], "accumulate_asset")
        self.assertEqual(list_spot_swings(path=self.db_path), [])

    def test_profitable_swing_can_close_while_another_remains_under_target(self):
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        for swing_id, price in (("swing-near-5", 5), ("swing-near-6", 6)):
            create_spot_swing(
                {
                    "swing_id": swing_id,
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "origin_side": "sell",
                    "trading_objective": "accumulate_cash",
                    "source": "strategy",
                },
                path=self.db_path,
            )
            append_spot_swing_execution(
                {
                    "execution_id": f"open-{swing_id}",
                    "swing_id": swing_id,
                    "symbol": "NEARUSDT",
                    "side": "sell",
                    "quantity": 10,
                    "price": price,
                    "source": "strategy",
                },
                path=self.db_path,
            )

        action = executor._plan_close(
            asset="NEAR",
            quote="USDT",
            current_price=4.8,
            available_quote=1000,
        )

        self.assertEqual(action["swing_id"], "swing-near-6")
        self.assertEqual(action["side"], "buy")

    def test_temporary_blocked_close_is_replanned_with_fresh_quantity(self):
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        first = executor._persist_close_action(
            "NEAR",
            "USDT",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": "swing-replanned-close",
                "requested_quantity": 4.8,
                "reason": {"quantity_basis": "available_quote"},
            },
        )
        update_spot_strategy_action(
            first["action_key"],
            {
                "status": "blocked",
                "error": "Partial Spot close would leave an untradeable remainder under Binance filters.",
            },
            path=self.db_path,
        )

        replanned = executor._persist_close_action(
            "NEAR",
            "USDT",
            {
                "action_type": "close",
                "side": "buy",
                "swing_id": "swing-replanned-close",
                "requested_quantity": 5.0,
                "reason": {"quantity_basis": "remaining_asset"},
            },
        )

        self.assertEqual(replanned["status"], "blocked")
        self.assertEqual(replanned["requested_quantity"], 5.0)
        self.assertEqual(replanned["reason"]["quantity_basis"], "remaining_asset")

    def test_live_signal_cycle_closes_every_asset_before_opening(self):
        self._signal_cycle(paused=False)

    def test_closed_treasury_keeps_buybacks_and_skips_openings(self):
        self._signal_cycle(paused=True)

    def _signal_cycle(self, paused):
        upsert_portfolio_asset_policy(
            {
                "asset_symbol": "XRP",
                "quote_symbol": "USDT",
                "target_quantity": 1000,
                "minimum_holding_pct": 80,
                "trading_objective": "accumulate_cash",
            },
            path=self.db_path,
        )
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        if paused:
            executor.set_spot_entries(True, 0)
        for asset_symbol, swing_id, side, price in (
            ("NEAR", "swing-near-close", "buy", 4),
            ("XRP", "swing-xrp-close", "sell", 2),
        ):
            create_spot_swing(
                {
                    "swing_id": swing_id,
                    "account_key": "manual_spot",
                    "asset_symbol": asset_symbol,
                    "quote_symbol": "USDT",
                    "origin_side": side,
                    "trading_objective": "accumulate_cash",
                    "source": "strategy",
                },
                path=self.db_path,
            )
            append_spot_swing_execution(
                {
                    "execution_id": f"open-{swing_id}",
                    "swing_id": swing_id,
                    "symbol": f"{asset_symbol}USDT",
                    "side": side,
                    "quantity": 10,
                    "price": price,
                    "source": "strategy",
                },
                path=self.db_path,
            )
        portfolio = {
            "holdings": [
                {
                    "asset_symbol": asset_symbol,
                    "quote_symbol": "USDT",
                    "target_quantity": 1000,
                    "minimum_holding_pct": 80,
                    "immediately_sellable_quantity": 200,
                    "market_price": price,
                }
                for asset_symbol, price in (("NEAR", 5), ("XRP", 1))
            ],
            "exchange": {"usdt_free": 1000},
            "summary": {"vault_reserve": 1000, "vault_reserve_spendable": 1000},
        }
        signals = [
            {
                **self.signal(1, 10),
                "asset_symbol": "NEAR",
                "current_price": 5,
                "base_tranches_pct": [10, 20, 30, 40],
            },
            {
                **self.signal(1, 10),
                "asset_symbol": "XRP",
                "opportunity": "buy",
                "current_price": 1,
                "rolling_change_pct": -10,
                "base_tranches_pct": [10, 20, 30, 40],
            },
        ]

        with patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, [])):
            ordered = executor.order_signals_for_execution(signals)
            for signal in ordered:
                executor.handle_signal(signal)

        self.assertEqual(
            [item["_execution_phase"] for item in ordered],
            [phase for phase in ("profit_close", "cleanup_close", "allocation") for _ in signals],
        )
        self.assertEqual(
            executor.executed_actions,
            [
                ("NEAR", "close", "profit_target"),
                ("XRP", "close", "profit_target"),
            ] + ([] if paused else [("NEAR", "open", None)]),
        )

    def test_signal_batch_reuses_one_portfolio_snapshot_for_idle_assets(self):
        executor = ProgressiveSpotSwingExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        portfolio = {
            "holdings": [
                {"asset_symbol": "NEAR", "quote_symbol": "USDT", "market_price": 5},
                {"asset_symbol": "XRP", "quote_symbol": "USDT", "market_price": 1},
            ],
            "exchange": {"usdt_free": 1000},
            "summary": {
                "vault_reserve": 1000,
                "vault_reserve_spendable": 100,
            },
        }
        signals = [
            {
                "asset_symbol": asset,
                "quote_symbol": "USDT",
                "opportunity": "hold",
                "level": 0,
                "current_price": price,
                "current_at_ms": 1_800_000_000_000,
            }
            for asset, price in (("NEAR", 5), ("XRP", 1))
        ]

        with (
            patch("bot.spot_strategy.load_portfolio_snapshot", return_value=(portfolio, [])) as load_snapshot,
            patch("bot.spot_strategy.plan_spot_strategy_action", return_value=None),
        ):
            ordered = executor.order_signals_for_execution(signals)
            for signal in ordered:
                executor.handle_signal(signal)

        load_snapshot.assert_called_once_with()

    def test_staged_cycle_reconciles_pending_action_only_once(self):
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        pending = {"status": "executing", "action_key": "pending-action"}

        with (
            patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio),
            patch.object(executor, "_reconcile_actions", return_value=pending) as reconcile,
        ):
            ordered = executor.order_signals_for_execution([self.signal(1, 10)])
            results = [executor.handle_signal(signal) for signal in ordered]

        reconcile.assert_called_once_with("NEAR", "USDT")
        self.assertEqual(results, [pending, pending, pending])
        self.assertFalse(hasattr(executor, "executed_actions"))

    def test_blocked_dust_close_falls_through_to_next_profitable_swing(self):
        executor = BlockingFirstProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
        )
        for swing_id, price, quantity in (
            ("swing-dust", 10, 0.001),
            ("swing-tradable", 8, 10),
        ):
            create_spot_swing(
                {
                    "swing_id": swing_id,
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "origin_side": "sell",
                    "trading_objective": "accumulate_cash",
                    "source": "strategy",
                },
                path=self.db_path,
            )
            append_spot_swing_execution(
                {
                    "execution_id": f"open-{swing_id}",
                    "swing_id": swing_id,
                    "symbol": "NEARUSDT",
                    "side": "sell",
                    "quantity": quantity,
                    "price": price,
                    "source": "strategy",
                },
                path=self.db_path,
            )

        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            result = executor.handle_signal(self.signal(1, 10))

        actions = list_spot_strategy_actions(path=self.db_path)
        self.assertEqual(result["profit_close_batch_swing_ids"], ["swing-tradable"])
        self.assertEqual(result["signal_action_count"], 2)
        self.assertEqual(
            {
                action["swing_id"]: action["status"]
                for action in actions
                if action["swing_id"] in {"swing-dust", "swing-tradable"}
            },
            {"swing-dust": "blocked", "swing-tradable": "completed"},
        )
        self.assertEqual(result["action_type"], "open")

    def test_live_cycle_executes_every_eligible_action_in_priority_order(self):
        executor = RecordingProgressiveExecutor(
            object(),
            logger=logging.getLogger("test.spot-progression"),
            db_path=self.db_path,
            cleanup_config=WaiterCleanupConfig(
                max_open_bargains_per_asset=10,
                deep_loss_unrealized_pnl_pct=-25,
                deep_loss_required_reverse_level=1,
            ),
        )
        swing_ids = ("swing-profit-8", "swing-profit-9", "swing-profit-10")
        for swing_id, price in zip(swing_ids, (8, 9, 10)):
            create_spot_swing(
                {
                    "swing_id": swing_id,
                    "account_key": "manual_spot",
                    "asset_symbol": "NEAR",
                    "quote_symbol": "USDT",
                    "origin_side": "sell",
                    "trading_objective": "accumulate_cash",
                    "source": "strategy",
                },
                path=self.db_path,
            )
            append_spot_swing_execution(
                {
                    "execution_id": f"open-{swing_id}",
                    "swing_id": swing_id,
                    "symbol": "NEARUSDT",
                    "side": "sell",
                    "quantity": 10,
                    "price": price,
                    "source": "strategy",
                },
                path=self.db_path,
            )

        cleanup_swing_id = "swing-cleanup-buy"
        create_spot_swing(
            {
                "swing_id": cleanup_swing_id,
                "account_key": "manual_spot",
                "asset_symbol": "NEAR",
                "quote_symbol": "USDT",
                "origin_side": "buy",
                "trading_objective": "accumulate_asset",
                "source": "strategy",
                "opened_at_ms": 1_800_000_000_000 - 100 * 24 * 60 * 60 * 1000,
            },
            path=self.db_path,
        )
        append_spot_swing_execution(
            {
                "execution_id": f"open-{cleanup_swing_id}",
                "swing_id": cleanup_swing_id,
                "symbol": "NEARUSDT",
                "side": "buy",
                "quantity": 10,
                "price": 8,
                "source": "strategy",
            },
            path=self.db_path,
        )

        with patch("bot.spot_strategy.load_portfolio_snapshot", side_effect=self.portfolio):
            result = executor.handle_signal(self.signal(1, 10))

        actions = list_spot_strategy_actions(path=self.db_path)
        self.assertEqual(result["profit_close_batch_count"], 3)
        self.assertEqual(set(result["profit_close_batch_swing_ids"]), set(swing_ids))
        self.assertEqual(result["signal_action_count"], 5)
        self.assertEqual(
            executor.executed_action_types,
            ["close", "close", "close", "close", "open"],
        )
        self.assertEqual(len(actions), 5)
        self.assertTrue(all(action["status"] == "completed" for action in actions))


if __name__ == "__main__":
    unittest.main()
