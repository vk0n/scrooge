from __future__ import annotations

import hashlib
import json
import math
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from api.services.portfolio_service import create_strategy_spot_order_intent, load_portfolio_snapshot
from bot.spot_execution import SpotOrderExecutor, SpotOrderValidationError
from core.spot_control import change_spot_entries, spot_entries
from core.spot_execution_rules import absorb_sell_dust
from core.spot_buyback import advance, DAY, pure_rv_goal, record_goal
from core.spot_ledger import append_treasury_event
from core.spot_swing import calculate_swing_economics
from core.runtime_db import (
    attach_spot_intelligence,
    save_spot_buyback,
    spot_inventory_recovery,
    runtime_db_transaction,
    complete_spot_accumulation_ladder_level,
    complete_spot_strategy_campaign_level,
    create_spot_swing,
    ensure_spot_capacity_cleanup_mark,
    ensure_spot_strategy_action,
    initialize_spot_strategy_campaign_capacity,
    list_spot_strategy_actions,
    list_spot_swing_executions,
    list_spot_swings,
    load_spot_order_intent,
    load_spot_strategy_campaign,
    load_spot_swing,
    reconcile_spot_accumulation_ladder_progress,
    reconcile_spot_strategy_campaign_progress,
    reserve_spot_order_intent,
    sync_spot_accumulation_ladder,
    sync_spot_strategy_campaign,
    update_spot_order_intent,
    update_spot_strategy_action,
)
from core.spot_progression import (
    ProgressiveSwingConfig,
    initialize_sell_campaign_capacity,
)
from core.spot_strategy import (
    SPOT_ACTION_PHASES,
    next_accumulation,
    plan_spot_strategy_action,
    spot_action_phase,
)
from core.spot_waiter_cleanup import WaiterCleanupConfig, is_cleanup_reason

ACTIVE_INTENT_STATUSES = {
    "queueing",
    "queued",
    "processing",
    "validated",
    "submitted",
    "accepted",
    "fill_confirmed",
    "accounting_error",
    "accounting_updated",
    "uncertain",
}
COMPLETED_INTENT_STATUSES = {"filled", "partially_filled"}
RETRYABLE_INTENT_STATUSES = {"failed", "rejected"}


def _is_permanent_close_block(error: object, action: dict[str, Any] | None = None) -> bool:
    message = str(error or "")
    reason = action.get("reason") if isinstance(action, dict) and isinstance(action.get("reason"), dict) else {}
    fixed_asset_quantity = reason.get("quantity_basis", "remaining_asset") == "remaining_asset"
    return fixed_asset_quantity and (
        "rounds to zero" in message or "Quantity is below Binance minimum" in message
    )


def _stable_key(*parts: object) -> str:
    payload = json.dumps(parts, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _intelligence_verdict(data: dict[str, Any], sale_block: str | None) -> str:
    block = data["block"]
    if block in {"zero_campaign_capacity", "not_sellable"} and sale_block:
        return sale_block
    if block and block != "capacity_cleanup_marked":
        return block
    if data["awaiting_close"]:
        return "awaiting_close"
    if data["marked_id"]:
        return "cleanup_marked"
    if data["last_action"]:
        return data["last_action"]
    if data["signal"] == "buy":
        if "accumulation" not in data:
            return "buy_reset"
        upcoming = data["accumulation"]["next"]
        if not upcoming:
            return "await_rearm"
        return "watch_dip" if upcoming["budget"] > 0 else "no_free_vault_reserve"
    if data["free_slots"] == 0:
        return "slots_full"
    if sale_block:
        return sale_block
    if data["next_trigger"]["kind"] == "reset":
        return "await_reset"
    return "watch_sale"


class ProgressiveSpotSwingExecutor:
    """Turns persisted signals into idempotent Swing actions through the unified executor."""

    def __init__(
        self,
        order_executor: SpotOrderExecutor,
        *,
        logger: Any,
        db_path: Path | None = None,
        config: ProgressiveSwingConfig | None = None,
        cleanup_config: WaiterCleanupConfig | None = None,
        account_key: str = "manual_spot",
    ) -> None:
        self.order_executor = order_executor
        self.logger = logger
        self.db_path = db_path
        self.config = config or ProgressiveSwingConfig()
        self.cleanup_config = cleanup_config or WaiterCleanupConfig()
        self.account_key = str(account_key or "manual_spot").strip() or "manual_spot"
        self._batch_portfolio: dict[str, Any] | None = None
        self._batch_signal_keys: set[tuple[str, str, int, str]] = set()
        self._batch_excluded_closes: dict[tuple[str, str, int], set[str]] = {}
        self._batch_reconciliation_results: dict[
            tuple[str, str, int], dict[str, Any] | None
        ] = {}
        self._deferred_candidates: dict[str, dict[str, Any]] = {}
        self._reviews: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.daily_reading = None
        self._entry_lock = threading.Lock()

    def set_spot_entries(self, paused: bool, revision: int) -> dict[str, Any]:
        # Do not hold up Futures reconciliation while an exchange call is in flight.
        if not self._entry_lock.acquire(blocking=False):
            raise ValueError("A Spot entry is already in progress. Check the Ledger before trying again.")
        try:
            return change_spot_entries(paused, revision, path=self.db_path)
        finally:
            self._entry_lock.release()

    def order_signals_for_execution(self, signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Schedule one live snapshot in portfolio-wide action phases."""
        self._batch_portfolio = None
        self._batch_signal_keys = set()
        self._batch_excluded_closes = {}
        self._batch_reconciliation_results = {}
        self._reviews.clear()
        portfolio, _ = load_portfolio_snapshot()
        self._batch_portfolio = portfolio
        staged = [
            {**signal, "_execution_phase": phase}
            for phase in SPOT_ACTION_PHASES
            for signal in signals
        ]
        self._batch_signal_keys = {
            (
                str(signal.get("asset_symbol") or "").strip().upper(),
                str(signal.get("quote_symbol") or "USDT").strip().upper() or "USDT",
                int(signal.get("evaluated_at_ms") or signal.get("current_at_ms") or 0),
                str(signal.get("_execution_phase") or ""),
            )
            for signal in staged
        }
        return staged

    def handle_signal(self, signal: dict[str, Any]) -> dict[str, Any] | None:
        phase = signal.get("_execution_phase")
        key = (signal.get("asset_symbol"), signal.get("quote_symbol"), signal.get("evaluated_at_ms"))
        review = self._reviews.setdefault(key, {}) if phase else {}
        try:
            return self._handle_signal(signal, review)
        except Exception:
            review["failed"] = True
            raise
        finally:
            # Earlier passes can close trades. Publish only the final planning context.
            if phase in (None, SPOT_ACTION_PHASES[-1]) and signal.get("updated_at_ms"):
                try:
                    attach_spot_intelligence(
                        signal, self._intelligence(signal, review), path=self.db_path
                    )
                except Exception:
                    self.logger.exception("spot_intelligence_unavailable asset=%s", key[0])

    def _intelligence(self, signal: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
        if review.get("failed"):
            return {"status": "error"}
        if not review.get("campaign"):
            return {"status": "pending" if review.get("pending") else "unavailable"}
        campaign = review["campaign"]
        decision = review.get("decision") or {}
        reason = decision.get("reason") or {}
        plan = review["plan"]
        marked_id = review.get("marked_id") or plan.get("marked_id")
        paused = not signal.get("strategy_eligible")
        block = review.get("blocked") or reason.get("hold_reason") or plan.get("block")
        if paused:
            block = signal.get("eligibility_reason") or "invalid_policy"
        sale_block = review.get("sale_block")
        if sale_block in {"balance_unverified", "trading_unavailable"} and not paused:
            block = sale_block
            paused = True
        levels = signal["levels_pct"]
        completed = int(campaign.get("highest_completed_level") or 0)
        sold = completed if campaign.get("active_side") == "sell" else 0
        capacity = campaign.get("campaign_capacity_quantity")
        consumed = campaign.get("campaign_consumed_quantity") or 0
        reset = campaign.get("active_side") == "sell" and (
            sold >= len(levels) or (capacity is not None and consumed >= capacity)
        )
        limit = signal.get("daily_market", {}).get("limit", self.cleanup_config.max_open_bargains_per_asset)
        data = {
            "daily_market": signal.get("daily_market"),
            "multiplier": signal.get("effect_multiplier"),
            "adjusted": signal.get("final_tranche_pct"),
            "trigger_kind": plan.get("trigger_kind"),
            "status": "ready",
            "signal": signal["opportunity"],
            "level": signal["level"],
            "levels": levels,
            "campaign_side": campaign.get("active_side"),
            "completed": completed,
            "capacity": capacity,
            "consumed": consumed,
            "next_trigger": None if paused else (
                {"kind": "reset"} if reset else {"kind": "sell", "level": sold + 1, "pct": levels[sold]}
            ),
            "sell_above": None if reset or paused else campaign.get("last_opening_price"),
            "open": review["open"],
            "limit": limit,
            "free_slots": max(0, limit - review["open"]) if limit is not None else None,
            "buyback_price": plan.get("buyback_price"),
            "buyback_id": plan.get("buyback_id"),
            "marked_id": marked_id,
            "reverse_level": self.cleanup_config.capacity_cleanup_required_reverse_level,
            "block": block,
            "last_action": review.get("last_action"),
            "awaiting_close": decision.get("action_type") == "close",
        }
        if signal.get("trading_objective") == "accumulate_asset":
            data["accumulation"] = {
                "levels": signal["accumulation_levels_pct"],
                "completed": campaign.get("accumulation_highest_completed_level") or 0,
                "next": None if paused else next_accumulation(
                    signal, campaign, available_quote=review["spendable"], config=self.config,
                ),
                "cooldown_until_ms": reason.get("cooldown_until_ms"),
                "rearm_started_at_ms": campaign.get("accumulation_rearm_started_at_ms"),
                "recovery_pct": signal["accumulation_rearm_recovery_pct"],
                "signal_above_pct": signal["accumulation_rearm_signal_above_pct"],
                "confirmation_hours": signal["accumulation_rearm_confirmation_hours"],
            }
        data["verdict"] = _intelligence_verdict(data, sale_block)
        return data

    def _handle_signal(self, signal: dict[str, Any], review: dict[str, Any]) -> dict[str, Any] | None:
        asset = str(signal.get("asset_symbol") or "").strip().upper()
        quote = str(signal.get("quote_symbol") or "USDT").strip().upper() or "USDT"
        opportunity = str(signal.get("opportunity") or "hold").strip().lower()
        level = int(signal.get("level") or 0)
        signal_at_ms = int(signal.get("evaluated_at_ms") or signal.get("current_at_ms") or 0)
        execution_phase = str(signal.get("_execution_phase") or "").strip() or None
        if not asset or opportunity not in {"hold", "buy", "sell"} or signal_at_ms <= 0:
            return None
        batch_key = (asset, quote, signal_at_ms)
        staged_signal_key = (*batch_key, execution_phase or "")
        use_batch_context = staged_signal_key in self._batch_signal_keys
        self._batch_signal_keys.discard(staged_signal_key)
        excluded_close_swing_ids = (
            self._batch_excluded_closes.setdefault(batch_key, set())
            if execution_phase is not None
            else set()
        )

        campaign = sync_spot_strategy_campaign(
            account_key=self.account_key,
            asset_symbol=asset,
            quote_symbol=quote,
            opportunity=opportunity,
            signal_level=level,
            signal_at_ms=signal_at_ms,
            path=self.db_path,
        )
        campaign = sync_spot_accumulation_ladder(
            account_key=self.account_key,
            asset_symbol=asset,
            quote_symbol=quote,
            rolling_change_pct=float(signal.get("rolling_change_pct") or 0.0),
            accumulation_level=int(
                signal.get("accumulation_level", signal.get("level")) or 0
            ),
            signal_at_ms=signal_at_ms,
            current_price=float(signal.get("current_price") or 0.0),
            rearm_recovery_pct=float(
                signal.get("accumulation_rearm_recovery_pct", 10.0)
            ),
            rearm_signal_above_pct=float(
                signal.get("accumulation_rearm_signal_above_pct", -5.0)
            ),
            rearm_confirmation_hours=float(
                signal.get("accumulation_rearm_confirmation_hours", 12.0)
            ),
            path=self.db_path,
        )
        if execution_phase is not None:
            if batch_key not in self._batch_reconciliation_results:
                self._batch_reconciliation_results[batch_key] = self._reconcile_actions(
                    asset,
                    quote,
                )
            pending = self._batch_reconciliation_results[batch_key]
        else:
            pending = self._reconcile_actions(asset, quote)
        if pending is not None:
            review["pending"] = True
            return pending
        reconciled_campaign = reconcile_spot_strategy_campaign_progress(
            account_key=self.account_key,
            asset_symbol=asset,
            quote_symbol=quote,
            campaign_id=str(campaign.get("campaign_id") or ""),
            path=self.db_path,
        )
        if (
            reconciled_campaign is not None
            and int(reconciled_campaign.get("highest_completed_level") or 0)
            > int(campaign.get("highest_completed_level") or 0)
        ):
            self.logger.warning(
                "spot_strategy_campaign_progress_repaired symbol=%s%s campaign_id=%s level=%s",
                asset,
                quote,
                reconciled_campaign.get("campaign_id"),
                reconciled_campaign.get("highest_completed_level"),
            )
        campaign = reconciled_campaign or campaign
        reconciled_accumulation = reconcile_spot_accumulation_ladder_progress(
            account_key=self.account_key,
            asset_symbol=asset,
            quote_symbol=quote,
            campaign_id=str(
                campaign.get("accumulation_cycle_id")
                or campaign.get("accumulation_campaign_id")
                or ""
            ),
            path=self.db_path,
        )
        campaign = reconciled_accumulation or campaign

        holding, available_quote, free_quote_reserve, available_accumulation_quote = (
            self._load_execution_context(asset, quote, refresh=not use_batch_context)
        )
        if holding is None:
            return None
        if (
            bool(signal.get("strategy_eligible"))
            and campaign.get("active_side") == "sell"
            and campaign.get("campaign_capacity_quantity") is None
        ):
            snapshot = initialize_sell_campaign_capacity(campaign, holding, config=self.config)
            campaign = initialize_spot_strategy_campaign_capacity(
                account_key=self.account_key,
                asset_symbol=asset,
                quote_symbol=quote,
                campaign_id=str(campaign.get("campaign_id") or ""),
                snapshot=snapshot,
                path=self.db_path,
            )
        current_price = float(signal.get("current_price") or holding.get("market_price") or 0.0)
        if not math.isfinite(current_price) or current_price <= 0:
            return None

        completed_actions: list[dict[str, Any]] = []
        while True:
            swing_states = self._swing_states(asset, quote)
            if "daily_market" in signal and swing_states:
                self._observe_buybacks(signal, swing_states, review, current_price)
            review.update(
                campaign=campaign, open=len(swing_states), spendable=available_accumulation_quote,
                sale_block=holding.get("sale_block"), plan={},
            )
            decision = plan_spot_strategy_action(
                signal,
                holding,
                campaign,
                swing_states,
                available_quote=available_quote,
                free_quote_reserve=free_quote_reserve,
                available_accumulation_quote=available_accumulation_quote,
                config=self.config,
                cleanup_config=self.cleanup_config,
                excluded_close_swing_ids=excluded_close_swing_ids,
                observation=review["plan"],
            )
            review["decision"] = decision
            if (signal.get("daily_market") and decision and
                    decision.get("reason",{}).get("hold_reason") == "max_open_bargains_per_asset"):
                append_treasury_event(code="spot_capacity_reached",
                    message=f"New {asset} sales paused at the daily Bargain limit. Existing Bargains stay open.",
                    source_ref=f"spot_capacity:{self.account_key}:{asset}:{quote}:{signal['daily_market']['day']}",
                    path=self.db_path)
            if decision is None:
                return self._signal_batch_result(asset, completed_actions)
            if decision["action_type"] == "hold":
                reason = decision.get("reason") if isinstance(decision.get("reason"), dict) else {}
                if (
                    reason.get("hold_reason") == "capacity_cleanup_marked"
                    and execution_phase in {None, "allocation"}
                ):
                    marked = ensure_spot_capacity_cleanup_mark(
                        str(decision.get("swing_id") or ""),
                        dict(reason.get("capacity_cleanup_mark") or {}),
                        path=self.db_path,
                    )
                    result = {
                        **decision,
                        "status": "completed",
                        "swing_id": marked["swing_id"],
                    }
                    completed_actions.append(result)
                    review["marked_id"] = marked["swing_id"]
                    self.logger.info(
                        "spot_capacity_cleanup_marked asset=%s swing_id=%s pnl=%s",
                        asset,
                        marked["swing_id"],
                        (marked.get("reference_state") or {})
                        .get("capacity_cleanup_mark", {})
                        .get("pnl_quote_after_estimated_fee"),
                    )
                return self._signal_batch_result(asset, completed_actions)
            if execution_phase is not None and spot_action_phase(decision) != execution_phase:
                return self._signal_batch_result(asset, completed_actions)

            action_type = str(decision["action_type"])
            if action_type in {"open", "accumulate_asset"} and self._defer_untradeable_candidate(
                asset=asset,
                quote=quote,
                signal=signal,
                campaign=campaign,
                decision=decision,
            ):
                message = self._deferred_candidates.get(f"{asset}:{quote}:{action_type}", {}).get("reason", "")
                review["blocked"] = (
                    "order_minimum" if "minimum" in message.lower() or "rounds to zero" in message
                    else "exchange_filters"
                )
                return self._signal_batch_result(asset, completed_actions)
            # Serialize admission through submission with the owner instruction.
            # Buybacks and reconciliation never depend on the entry policy.
            with self._entry_lock if action_type != "close" else nullcontext():
                if action_type != "close" and spot_entries(self.db_path)["paused"]:
                    review["blocked"] = "treasury_closed"
                    return self._signal_batch_result(asset, completed_actions)
                if action_type == "close":
                    action = self._persist_close_action(asset, quote, decision)
                else:
                    action = self._persist_campaign_action(
                        asset=asset,
                        quote=quote,
                        opportunity=opportunity,
                        level=level,
                        signal=signal,
                        signal_at_ms=signal_at_ms,
                        current_price=current_price,
                        campaign=campaign,
                        decision=decision,
                    )

                if (
                    action_type == "close"
                    and action["status"] == "blocked"
                    and _is_permanent_close_block(action.get("error"), action)
                ):
                    review["blocked"] = "close_minimum"
                    excluded_close_swing_ids.add(str(decision["swing_id"]))
                    continue
                if action["status"] == "completed":
                    result = self._complete_action(action)
                elif action_type == "campaign_only":
                    result = self._complete_action(action)
                else:
                    result = self._execute_action(action)

            if result.get("status") == "blocked" and action_type == "close":
                review["blocked"] = "close_blocked"
                excluded_close_swing_ids.add(str(decision["swing_id"]))
                continue
            if result.get("status") != "completed":
                review["blocked"] = "order_blocked" if result.get("status") == "blocked" else "pending"
                return result

            completed_actions.append(result)
            if action_type != "campaign_only":
                review["last_action"] = action_type
            if action_type == "close":
                excluded_close_swing_ids.add(str(decision["swing_id"]))

            holding, available_quote, free_quote_reserve, available_accumulation_quote = (
                self._load_execution_context(asset, quote, refresh=True)
            )
            if holding is None:
                return self._signal_batch_result(asset, completed_actions)
            campaign = load_spot_strategy_campaign(
                asset,
                account_key=self.account_key,
                quote_symbol=quote,
                path=self.db_path,
            ) or campaign

    def _defer_untradeable_candidate(
        self,
        *,
        asset: str,
        quote: str,
        signal: dict[str, Any],
        campaign: dict[str, Any],
        decision: dict[str, Any],
    ) -> bool:
        action_type = str(decision["action_type"])
        signal_level = int(decision.get("signal_level") or signal.get("level") or 0)
        campaign_id = str(
            (
                campaign.get("accumulation_cycle_id")
                or campaign.get("accumulation_campaign_id")
                or ""
            )
            if action_type == "accumulate_asset"
            else campaign.get("campaign_id") or ""
        )
        candidate_key = f"{action_type}:{campaign_id}:level:{signal_level}"
        if action_type == "open" and decision["side"] == "sell":
            # An order may be retried after the daily reading has changed.
            existing = load_spot_swing(f"swing-{_stable_key(candidate_key)[:24]}", path=self.db_path)
            decision["initial_goal"] = (
                existing["reference_state"].get("initial_goal", self.config.close_profit_pct)
                if existing else pure_rv_goal(signal.get("daily_market"), self.config.close_profit_pct)
            )
        preflight = getattr(self.order_executor, "preflight_strategy_candidate", None)
        if not callable(preflight):
            return False
        deferred_state_key = f"{asset}:{quote}:{action_type}"
        reason = decision.get("reason") if isinstance(decision.get("reason"), dict) else {}
        try:
            info = preflight(
                asset_symbol=asset,
                quote_symbol=quote,
                side=str(decision.get("side") or ""),
                action_type=action_type,
                requested_quantity=float(decision["requested_quantity"]),
                market_price=float(signal.get("current_price") or 0.0),
                trading_objective=str(signal.get("trading_objective") or ""),
                initial_goal=decision.get("initial_goal"),
                minimum_opening_price_exclusive=reason.get(
                    "minimum_opening_price_exclusive"
                ),
                maximum_opening_price_exclusive=reason.get(
                    "maximum_opening_price_exclusive"
                ),
            )
            if action_type == "open" and decision["side"] == "sell" and isinstance(info, dict):
                price = float(signal["current_price"])
                quantity, extra = absorb_sell_dust(
                    info, decision["requested_quantity"], reason["sellable_before"],
                    reason["campaign_remaining_quantity"], market_price=price,
                    trading_objective=signal["trading_objective"],
                    close_profit_pct=decision["initial_goal"],
                    estimated_fee_rate=self.config.estimated_fee_rate,
                    minimum_opening_price_exclusive=reason.get("minimum_opening_price_exclusive"),
                )
                if extra:
                    decision["requested_quantity"] = quantity
                    reason["absorbed_quote"] = extra * price
        except SpotOrderValidationError as exc:
            message = str(exc)
            existing = self._deferred_candidates.get(deferred_state_key)
            if (
                existing is None
                or existing.get("action_key") != candidate_key
                or existing.get("reason") != message
            ):
                self.logger.info(
                    "spot_strategy_candidate_deferred action_key=%s asset=%s reason=%s",
                    candidate_key,
                    asset,
                    message,
                )
                existing = {
                    "action_key": candidate_key,
                    "reason": message,
                    "evaluation_count": 0,
                }
            existing["evaluation_count"] = int(existing.get("evaluation_count") or 0) + 1
            self._deferred_candidates[deferred_state_key] = existing
            return True

        deferred = self._deferred_candidates.get(deferred_state_key)
        if deferred is not None and deferred.get("action_key") == candidate_key:
            self._deferred_candidates.pop(deferred_state_key, None)
            self.logger.info(
                "spot_strategy_candidate_resumed action_key=%s asset=%s deferred_evaluations=%s",
                candidate_key,
                asset,
                deferred.get("evaluation_count"),
            )
        return False

    def _persist_campaign_action(
        self,
        *,
        asset: str,
        quote: str,
        opportunity: str,
        level: int,
        signal: dict[str, Any],
        signal_at_ms: int,
        current_price: float,
        campaign: dict[str, Any],
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        action_type = str(decision["action_type"])
        signal_level = int(decision.get("signal_level") or level)
        if action_type == "accumulate_asset":
            campaign_id = str(
                campaign.get("accumulation_cycle_id")
                or campaign.get("accumulation_campaign_id")
                or ""
            )
        else:
            campaign_id = str(campaign.get("campaign_id") or "")
        quantity = float(decision["requested_quantity"])
        action_side = str(decision.get("side") or opportunity)
        action_key = f"{action_type}:{campaign_id}:level:{signal_level}"
        swing_id = f"swing-{_stable_key(action_key)[:24]}" if action_type == "open" else None
        reason = decision["reason"]
        action = ensure_spot_strategy_action(
            {
                "action_key": action_key,
                "account_key": self.account_key,
                "asset_symbol": asset,
                "quote_symbol": quote,
                "campaign_id": campaign_id,
                "action_type": action_type,
                "side": action_side,
                "signal_level": signal_level,
                "swing_id": swing_id,
                "requested_quantity": quantity,
                "reason": reason,
            },
            path=self.db_path,
        )
        if action["status"] in {"planned", "retryable", "blocked"}:
            action = update_spot_strategy_action(
                action_key,
                {"requested_quantity": quantity, "reason_json": reason},
                path=self.db_path,
            ) or action
        if action_type == "open" and load_spot_swing(str(swing_id), path=self.db_path) is None:
            create_spot_swing(
                {
                    "swing_id": swing_id,
                    "account_key": self.account_key,
                    "asset_symbol": asset,
                    "quote_symbol": quote,
                    "origin_side": action_side,
                    "trading_objective": signal.get("trading_objective"),
                    "planned_quantity": quantity,
                    "reference_state": {
                        "rolling_reference_price": signal.get("reference_price"),
                        "signal_price": current_price,
                        "signal_at_ms": signal_at_ms,
                        "initial_goal": decision.get("initial_goal", self.config.close_profit_pct),
                        "campaign_id": campaign_id,
                        "signal_level": signal_level,
                    },
                    "strategy_reason": reason,
                    "source": "strategy",
                    "opened_at_ms": signal_at_ms,
                },
                path=self.db_path,
            )
        return action

    def _load_execution_context(
        self,
        asset: str,
        quote: str,
        *,
        refresh: bool = True,
    ) -> tuple[dict[str, Any] | None, float, float, float]:
        portfolio = self._batch_portfolio if not refresh else None
        if portfolio is None:
            portfolio, _ = load_portfolio_snapshot()
            self._batch_portfolio = portfolio
        holding = next(
            (
                item
                for item in portfolio.get("holdings", [])
                if item.get("asset_symbol") == asset and item.get("quote_symbol") == quote
            ),
            None,
        )
        exchange = portfolio.get("exchange") if isinstance(portfolio.get("exchange"), dict) else {}
        summary = portfolio.get("summary") if isinstance(portfolio.get("summary"), dict) else {}
        exchange_quote = max(0.0, float(exchange.get("usdt_free") or 0.0))
        managed_quote = max(
            0.0,
            float(summary.get("vault_reserve") or summary.get("dry_powder") or 0.0),
        )
        free_quote = max(
            0.0,
            float(
                summary.get(
                    "vault_reserve_spendable",
                    summary.get("vault_reserve_available"),
                )
                or 0.0
            ),
        )
        return (
            holding,
            min(exchange_quote, managed_quote),
            min(exchange_quote, free_quote),
            min(exchange_quote, free_quote),
        )

    def _signal_batch_result(
        self,
        asset: str,
        results: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not results:
            return None
        profit_closes = [
            result
            for result in results
            if result.get("action_type") == "close"
            and (result.get("reason") or {}).get("close_reason") == "profit_target"
        ]
        profit_swing_ids = [str(result.get("swing_id") or "") for result in profit_closes]
        self.logger.info(
            "spot_signal_batch_completed asset=%s count=%s action_types=%s",
            asset,
            len(results),
            [str(result.get("action_type") or "") for result in results],
        )
        return {
            **results[-1],
            "signal_action_count": len(results),
            "signal_action_keys": [str(result.get("action_key") or "") for result in results],
            "profit_close_batch_count": len(profit_closes),
            "profit_close_batch_swing_ids": profit_swing_ids,
        }

    def _plan_close(
        self,
        *,
        asset: str,
        quote: str,
        current_price: float,
        available_quote: float,
    ) -> dict[str, Any] | None:
        decision = plan_spot_strategy_action(
            {"opportunity": "hold", "current_price": current_price},
            {},
            {},
            self._swing_states(asset, quote),
            available_quote=available_quote,
            config=self.config,
            cleanup_config=self.cleanup_config,
        )
        if decision is None or decision["action_type"] != "close":
            return None
        return self._persist_close_action(asset, quote, decision)

    def _minute_page(self, symbol, first, end):
        """One bounded page per asset per cycle. Commit progress only for continuous closes."""
        last = min(end, first + 999 * 60_000)
        rows = self.order_executor.client.get_klines(
            symbol=symbol, interval="1m", startTime=first-60_000, endTime=last-1,
            limit=(last-first)//60_000 + 1,
        )
        minutes = []
        for row in rows:
            ts, close = int(row[6])+1, float(row[4])
            if ts < first:
                continue
            if ts != first + len(minutes)*60_000 or ts > last or not 0 < close < math.inf:
                raise ValueError("Invalid or discontinuous Spot minute history")
            minutes.append((ts, close))
        if not minutes or minutes[-1][0] != last:
            raise ValueError("Incomplete Spot minute history")
        return minutes

    def _observe_buybacks(self, signal, items, review, price):
        now = int(signal["current_at_ms"])
        market = signal["daily_market"]
        end = (now+1)//60_000*60_000
        symbol = signal["market_symbol"]
        gap = spot_inventory_recovery(self.account_key, path=self.db_path).get(
            (signal["asset_symbol"], signal["quote_symbol"]), {}).get("gap", 0.)
        changes = []
        pending = []
        for item in items:
            swing = item["swing"]
            if swing["origin_side"] != "sell":
                continue
            ref = swing["reference_state"]
            opened = min((e["executed_at_ms"] for e in item["executions"] if e["side"] == "sell"),
                         default=swing["opened_at_ms"])
            economics = calculate_swing_economics(swing, item["executions"], current_price=price)
            entry = economics["weighted_opening_price"]
            if not entry:
                continue
            previous = ref.get("buyback")
            state = previous
            initial = ref.get("initial_goal", self.config.close_profit_pct)
            if now < opened + 14*DAY:
                state = previous or record_goal(None, advance(None, opened, entry, initial, market, now, price))
                item["buyback"] = state
            else:
                # Legacy positions without a checkpoint start observing now.
                boundary = ((opened + 14*DAY + 59_999)//60_000)*60_000
                first = max(boundary, (previous["as_of"]//60_000+1)*60_000 if previous else end)
                if previous and previous["as_of"] == end and previous["phase"] != "Static":
                    item.update(buyback=previous, economics=economics, gap=gap)
                elif first <= end:
                    pending.append((first, item, opened, entry, initial, economics, previous))
                continue
            item.update(economics=economics, gap=gap)
            if state is not previous:
                changes.append((swing["swing_id"],state,(previous or {}).get("phase")))

        if pending and "minutes" not in review:
            try:
                review["minutes"] = self._minute_page(symbol, min(p[0] for p in pending), end)
            except Exception as exc:
                review["minutes"] = []
                self.logger.warning("spot_minute_unavailable symbol=%s error=%s", symbol, exc)
        readings = {market["day"]: market}
        for first, item, opened, entry, initial, economics, previous in pending:
            state = previous
            for ts, close in review["minutes"]:
                if ts < first:
                    continue
                day = ts//DAY
                if day not in readings and self.daily_reading:
                    readings[day] = self.daily_reading(symbol, ts-1)
                reading = readings.get(day)
                if not reading or (reading["adjustment"] is None and (state or {}).get("phase") != "Armed"):
                    # A missed Arm would change every later decision. Retry this minute.
                    break
                state = record_goal(state, advance(state, opened, entry, initial, reading, ts, close))
            if state and state["as_of"] == end:
                item.update(buyback=state, economics=economics, gap=gap)
            if state is not previous:
                changes.append((item["swing"]["swing_id"],state,(previous or {}).get("phase")))
        if changes:
            with runtime_db_transaction(path=self.db_path, write=True) as tx:
                for sid, state, old_phase in changes:
                    if not save_spot_buyback(sid, state, path=tx):
                        raise RuntimeError("Bargain changed during market observation")
                    if old_phase != state["phase"] and state["phase"] != "Static":
                        title = f"{signal['asset_symbol']} Bargain #{sid[-8:]}"
                        if old_phase in (None,"Static"):
                            append_treasury_event(code="spot_adaptive",message=f"{title} entered the Adaptive phase.",
                                source_ref=f"spot_adaptive:{sid}",path=tx)
                        if state["phase"]=="Armed":
                            append_treasury_event(code="spot_armed",
                                message=f"{title} armed at ${state['arm_price']:.8g}.",
                                source_ref=f"spot_armed:{sid}",path=tx)

    def _swing_states(self, asset: str, quote: str) -> list[dict[str, Any]]:
        states: list[dict[str, Any]] = []
        for swing in list_spot_swings(
            account_key=self.account_key,
            asset_symbol=asset,
            quote_symbol=quote,
            materialized_only=True,
            path=self.db_path,
        ):
            if swing["source"] != "strategy" or swing["status"] not in {"open", "partially_closed"}:
                continue
            states.append(
                {
                    "swing": swing,
                    "executions": list_spot_swing_executions(swing["swing_id"], path=self.db_path),
                }
            )
        return states

    def _persist_close_action(
        self,
        asset: str,
        quote: str,
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        executions = list_spot_swing_executions(decision["swing_id"], path=self.db_path)
        candidate = {
            "action_key": (
                f"close:{decision['swing_id']}:"
                f"{_stable_key([item['execution_id'] for item in executions])[:16]}"
            ),
            "account_key": self.account_key,
            "asset_symbol": asset,
            "quote_symbol": quote,
            **decision,
        }
        action = ensure_spot_strategy_action(candidate, path=self.db_path)
        if action["status"] in {"planned", "retryable", "blocked"}:
            action = update_spot_strategy_action(
                action["action_key"],
                {
                    "requested_quantity": candidate["requested_quantity"],
                    "reason_json": candidate["reason"],
                },
                path=self.db_path,
            ) or action
        return action

    def _reconcile_actions(self, asset: str, quote: str) -> dict[str, Any] | None:
        actions = list_spot_strategy_actions(
            account_key=self.account_key,
            asset_symbol=asset,
            quote_symbol=quote,
            statuses={"planned", "intent_created", "executing", "retryable"},
            path=self.db_path,
        )
        for action in actions:
            intent = load_spot_order_intent(action["intent_id"], path=self.db_path) if action.get("intent_id") else None
            if intent is not None and intent["status"] in COMPLETED_INTENT_STATUSES:
                self._complete_action(action)
                continue
            if intent is not None and intent["status"] in {
                "previewed",
                "queueing",
                "queued",
                *RETRYABLE_INTENT_STATUSES,
            }:
                # No exchange order can still be live in these states. Require the
                # current signal planner to authorize a replacement instead of
                # blindly replaying an action from an older campaign or signal.
                if intent["status"] in {"previewed", "queueing", "queued"}:
                    update_spot_order_intent(
                        intent["intent_id"],
                        {
                            "status": "failed",
                            "error": "Strategy action is waiting for a fresh signal replan.",
                        },
                        expected_statuses={"previewed", "queueing", "queued"},
                        path=self.db_path,
                    )
                update_spot_strategy_action(
                    action["action_key"],
                    {
                        "status": "blocked",
                        "error": "Strategy action is waiting for a fresh signal replan.",
                    },
                    path=self.db_path,
                )
                continue
            if intent is not None and intent["status"] in ACTIVE_INTENT_STATUSES:
                result = self._execute_action(action)
                if result.get("status") == "blocked" and _is_permanent_close_block(result.get("error"), result):
                    continue
                if result.get("status") == "completed":
                    continue
                return result
        return None

    def _execute_action(self, action: dict[str, Any]) -> dict[str, Any]:
        intent = load_spot_order_intent(action["intent_id"], path=self.db_path) if action.get("intent_id") else None
        try:
            if intent is None or intent["status"] in RETRYABLE_INTENT_STATUSES:
                attempt = int(action.get("attempt_count") or 0) + 1
                try:
                    intent = create_strategy_spot_order_intent(
                        {
                            "asset_symbol": action["asset_symbol"],
                            "quote_symbol": action["quote_symbol"],
                            "side": action["side"],
                            "quantity": action["requested_quantity"],
                            "swing_id": action["swing_id"],
                            "strategy_action_type": action["action_type"],
                            "strategy_action_key": action["action_key"],
                            "minimum_opening_price_exclusive": (
                                action.get("reason") or {}
                            ).get("minimum_opening_price_exclusive"),
                            "maximum_opening_price_exclusive": (
                                action.get("reason") or {}
                            ).get("maximum_opening_price_exclusive"),
                            "reason_text": (
                                "Bargain opening sale."
                                if action["action_type"] == "open"
                                else "Treasury accumulation from Free Vault Reserve."
                                if action["action_type"] == "accumulate_asset"
                                else (
                                    "Automated stale Bargain cleanup."
                                    if is_cleanup_reason((action.get("reason") or {}).get("close_reason"))
                                    else "Bargain buyback."
                                )
                            ),
                            "reason": action["reason"],
                        }
                    )
                except ValueError as exc:
                    blocked = update_spot_strategy_action(
                        action["action_key"],
                        {
                            "status": "blocked",
                            "attempt_count": attempt,
                            "error": str(exc)[:500],
                        },
                        path=self.db_path,
                    ) or action
                    self.logger.info(
                        "spot_strategy_action_blocked action_key=%s swing_id=%s error=%s",
                        action["action_key"],
                        action["swing_id"],
                        exc,
                    )
                    return blocked
                action = update_spot_strategy_action(
                    action["action_key"],
                    {
                        "intent_id": intent["intent_id"],
                        "status": "intent_created",
                        "attempt_count": attempt,
                        "error": None,
                    },
                    path=self.db_path,
                ) or action
            if intent["status"] == "previewed":
                _, acquired = reserve_spot_order_intent(
                    intent["intent_id"],
                    command_id=f"strategy:{action['action_key']}:{action['attempt_count']}",
                    path=self.db_path,
                )
                if acquired:
                    update_spot_order_intent(
                        intent["intent_id"],
                        {"status": "queued"},
                        expected_statuses={"queueing"},
                        path=self.db_path,
                    )
            update_spot_strategy_action(action["action_key"], {"status": "executing"}, path=self.db_path)
            result = self.order_executor.execute(intent["intent_id"])
            completed = self._complete_action(action)
            self.logger.info(
                "spot_strategy_action_completed action_key=%s action_type=%s swing_id=%s intent_id=%s",
                action["action_key"],
                action["action_type"],
                action["swing_id"],
                intent["intent_id"],
            )
            return {**completed, "result": result}
        except SpotOrderValidationError as exc:
            blocked = update_spot_strategy_action(
                action["action_key"],
                {"status": "blocked", "error": str(exc)[:500]},
                path=self.db_path,
            ) or action
            self.logger.info(
                "spot_strategy_action_blocked action_key=%s swing_id=%s error=%s",
                action["action_key"],
                action["swing_id"],
                exc,
            )
            return blocked
        except Exception as exc:  # noqa: BLE001
            persisted_intent = (
                load_spot_order_intent(intent["intent_id"], path=self.db_path)
                if intent is not None
                else None
            )
            next_status = (
                "executing"
                if persisted_intent is not None and persisted_intent["status"] in ACTIVE_INTENT_STATUSES
                else "retryable"
            )
            updated = update_spot_strategy_action(
                action["action_key"],
                {"status": next_status, "error": str(exc)[:500]},
                path=self.db_path,
            )
            self.logger.warning(
                "spot_strategy_action_deferred action_key=%s status=%s error=%s",
                action["action_key"],
                next_status,
                exc,
            )
            return updated or action

    def _complete_action(self, action: dict[str, Any]) -> dict[str, Any]:
        intent = load_spot_order_intent(action.get("intent_id"), path=self.db_path) if action.get("intent_id") else None
        completed_at_ms = int(intent["updated_at_ms"]) if intent is not None else int(action["updated_at_ms"])
        if (
            action["action_type"] in {"open", "campaign_only"}
            and action.get("campaign_id")
            and action.get("signal_level")
        ):
            consumed_quantity = 0.0
            if action["action_type"] == "open" and intent is not None:
                consumed_quantity = float(intent.get("executed_quantity") or 0.0)
            opening_price = (
                float(intent.get("average_price"))
                if action["action_type"] in {"open", "accumulate_asset"}
                and intent is not None
                and intent.get("average_price") is not None
                else None
            )
            complete_spot_strategy_campaign_level(
                account_key=action["account_key"],
                asset_symbol=action["asset_symbol"],
                quote_symbol=action["quote_symbol"],
                campaign_id=action["campaign_id"],
                signal_level=int(action["signal_level"]),
                consumed_quantity=consumed_quantity,
                opening_price=opening_price,
                action_key=action["action_key"] if consumed_quantity > 0 else None,
                path=self.db_path,
            )
        elif (
            action["action_type"] == "accumulate_asset"
            and action.get("campaign_id")
            and action.get("signal_level")
        ):
            opening_price = (
                float(intent.get("average_price"))
                if intent is not None and intent.get("average_price") is not None
                else None
            )
            complete_spot_accumulation_ladder_level(
                account_key=action["account_key"],
                asset_symbol=action["asset_symbol"],
                quote_symbol=action["quote_symbol"],
                campaign_id=action["campaign_id"],
                signal_level=int(action["signal_level"]),
                opening_price=opening_price,
                executed_at_ms=completed_at_ms,
                path=self.db_path,
            )
        updated = update_spot_strategy_action(
            action["action_key"],
            {"status": "completed", "error": None, "completed_at_ms": completed_at_ms},
            path=self.db_path,
        )
        return updated or action
