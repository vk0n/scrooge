from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config_service import load_treasury_strategy_config


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


_PROJECT_ROOT = _project_root()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.append(str(_PROJECT_ROOT))

from core.fee_fuel import FUEL_PURPOSE, parse_budget, project_fuel, spendable_for_fuel  # noqa: E402
from core.spot_control import spot_entries  # noqa: E402
from core.runtime_db import (  # noqa: E402
    append_portfolio_transaction,
    consume_portfolio_retained_cash,
    count_portfolio_transactions,
    credit_portfolio_retained_cash,
    create_spot_order_intent,
    ensure_portfolio_asset_policies,
    load_exchange_account_snapshot,
    load_spot_order_intent,
    load_spot_swing,
    list_spot_order_status_events,
    list_spot_accumulation_target_ratchets,
    list_spot_signal_snapshots,
    list_spot_swing_executions,
    list_spot_swing_executions_bulk,
    list_spot_swings,
    list_portfolio_daily_snapshots,
    list_portfolio_transactions,
    load_portfolio_cash_policy,
    load_portfolio_target_history,
    load_runtime_state_snapshot,
    runtime_db_path,
    runtime_db_transaction,
    upsert_portfolio_cash_policy,
    upsert_portfolio_asset_policy,
    upsert_portfolio_daily_snapshot,
    update_portfolio_transaction_status,
)
from core.spot_accounting import backfill_spot_quote_legs  # noqa: E402
from core.spot_execution_rules import BelowOrderMinimum, normalize_market_quantity, validate_strategy_order_candidate  # noqa: E402
from core.spot_policy import calculate_spot_inventory_policy  # noqa: E402
from core.spot_progression import plan_opening_quantity  # noqa: E402
from core.spot_strategy import spot_policy_eligibility  # noqa: E402
from core.spot_swing import calculate_sell_origin_committed_quote, calculate_swing_economics  # noqa: E402
from core.runtime_db import spot_inventory_recovery
from core.spot_buyback import portfolio_recovery_pct, pure_rv_goal
from core.spot_effective_cost import replay_treasury_target_costs  # noqa: E402
from core.spot_strategy_config import TreasuryStrategyConfig  # noqa: E402
from core.spot_ledger import (  # noqa: E402
    append_treasury_event,
    project_portfolio_transaction,
    spot_order_presentation_message,
)

DEFAULT_ACCOUNT_KEY = "manual_spot"
DEFAULT_QUOTE = "USDT"
STABLE_ASSETS = {"USDT", "USDC", "FDUSD", "BUSD", "DAI", "TUSD", "USD"}
TRANSACTION_TYPES = {"buy", "sell", "deposit", "withdraw", "adjustment"}
CUSTODY_LOCATIONS = {"unassigned", "binance", "cold_storage"}
PRICE_CACHE_SECONDS = float(os.getenv("SCROOGE_PORTFOLIO_PRICE_CACHE_SECONDS", "30") or "30")
PRICE_TIMEOUT_SECONDS = float(os.getenv("SCROOGE_PORTFOLIO_PRICE_TIMEOUT_SECONDS", "4") or "4")
SPOT_BALANCE_STALE_AFTER_SECONDS = float(os.getenv("SCROOGE_SPOT_BALANCE_STALE_AFTER_SECONDS", "180") or "180")
SPOT_ORDER_PREVIEW_TTL_SECONDS = float(os.getenv("SCROOGE_SPOT_ORDER_PREVIEW_TTL_SECONDS", "60") or "60")
ASSET_LEDGER_PAGE_SIZE = 5
ASSET_LEDGER_FILTERS = {"all", "open", "closed"}
BARGAIN_LEDGER_SORTS = {"date", "pnl"}
BARGAIN_LEDGER_DIRECTIONS = {"asc", "desc"}
SPOT_TICKER = "https://api.binance.com/api/v3/ticker/price"
PRICE_ENDPOINTS = [
    endpoint.strip()
    for endpoint in (
        os.getenv(
            "SCROOGE_PORTFOLIO_PRICE_ENDPOINTS",
            f"{SPOT_TICKER},https://fapi.binance.com/fapi/v1/ticker/price",
        )
        or ""
    ).split(",")
    if endpoint.strip()
]

_PRICE_CACHE: dict[str, tuple[float, float, str]] = {}


def _clean_symbol(value: Any, *, default: str | None = None) -> str:
    text = str(value or default or "").strip().upper()
    return "".join(char for char in text if char.isalnum())


def _as_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric != numeric:
        return None
    return numeric


def _format_quantity(value: Any) -> str:
    numeric = _as_float(value)
    if numeric is None:
        return "0"
    return f"{numeric:,.8f}".rstrip("0").rstrip(".")


def _now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _spot_execution_enabled() -> bool:
    return str(os.getenv("SCROOGE_SPOT_EXECUTION_ENABLED", "0") or "0").strip().lower() not in {
        "",
        "0",
        "false",
        "no",
        "off",
    }


def treasury_transfer_enabled() -> bool:
    return str(os.getenv("SCROOGE_TREASURY_TRANSFER_ENABLED", "0") or "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _price_state() -> dict[str, Any]:
    try:
        state = load_runtime_state_snapshot()
    except OSError:
        return {}
    return state if isinstance(state, dict) else {}


def _local_price(asset_symbol: str, quote_symbol: str, state: dict[str, Any] | None = None):
    if asset_symbol in STABLE_ASSETS and quote_symbol in STABLE_ASSETS:
        return 1.0, None, _now_text()

    pair = f"{asset_symbol}{quote_symbol}"
    if state is None:
        state = _price_state()
    if _clean_symbol(state.get("symbol")) == pair:
        price = _as_float(state.get("last_price"))
        if price is not None:
            return price, None, str(state.get("last_price_updated_at") or "").strip() or None
    cached = _PRICE_CACHE.get(pair)
    if cached is not None and time.monotonic() - cached[0] <= PRICE_CACHE_SECONDS:
        return cached[1], None, cached[2]
    return None


def _fetch_market_price(asset_symbol: str, quote_symbol: str) -> tuple[float | None, str | None, str | None]:
    local = _local_price(asset_symbol, quote_symbol)
    if local is not None:
        return local
    pair = f"{asset_symbol}{quote_symbol}"
    now = time.monotonic()
    last_error: str | None = None
    for endpoint in PRICE_ENDPOINTS:
        url = f"{endpoint}?{urllib.parse.urlencode({'symbol': pair})}"
        try:
            with urllib.request.urlopen(url, timeout=PRICE_TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            continue
        price = _as_float(payload.get("price") if isinstance(payload, dict) else None)
        if price is not None:
            fetched_at = _now_text()
            _PRICE_CACHE[pair] = (now, price, fetched_at)
            return price, None, fetched_at
    return None, f"Market price unavailable for {pair}: {last_error or 'no price source returned a value'}", None


def _spot_tickers(symbols: list[str]) -> dict[str, tuple[float, None, str]]:
    """Only the standard Spot endpoint supports the symbols query."""
    url = SPOT_TICKER + "?" + urllib.parse.urlencode({"symbols": json.dumps(symbols, separators=(",", ":"))})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=PRICE_TIMEOUT_SECONDS) as response:
            rows = json.loads(response.read())
    except (OSError, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}
    fetched = _now_text()
    prices = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("symbol") not in symbols:
            continue
        price = _as_float(row.get("price"))
        if price is None or not math.isfinite(price) or price <= 0:
            continue
        symbol = row["symbol"]
        prices[symbol] = (price, None, fetched)
        cached = _PRICE_CACHE.get(symbol)
        if not cached or started >= cached[0]:
            _PRICE_CACHE[symbol] = (started, price, fetched)
    return prices


def _fetch_market_prices(
    pairs: list[tuple[str, str]],
) -> dict[tuple[str, str], tuple[float | None, str | None, str | None]]:
    unique_pairs = list(dict.fromkeys(pairs))
    prices = {}
    if len(unique_pairs) > 1 and PRICE_ENDPOINTS[:1] == [SPOT_TICKER]:
        state = _price_state()
        for pair in unique_pairs:
            local = _local_price(*pair, state)
            if local is not None:
                prices[pair] = local
        missing = [pair for pair in unique_pairs if pair not in prices]
        # Bound URL length. A delisted pair can invalidate the whole batch;
        # unresolved symbols retain the original per-pair fallback chain.
        for start in range(0, len(missing), 50):
            batch = missing[start:start + 50]
            if len(batch) > 1:
                tickers = _spot_tickers(["".join(pair) for pair in batch])
                for pair in batch:
                    if "".join(pair) in tickers:
                        prices[pair] = tickers["".join(pair)]
    pending = [pair for pair in unique_pairs if pair not in prices]
    if len(pending) == 1:
        prices[pending[0]] = _fetch_market_price(*pending[0])
    elif pending:
        with ThreadPoolExecutor(max_workers=min(8, len(pending))) as executor:
            prices.update(zip(pending, executor.map(lambda pair: _fetch_market_price(*pair), pending)))
    return {pair: prices[pair] for pair in unique_pairs}


def _clean_custody(value: Any, *, default: str = "unassigned") -> str:
    normalized = str(value or default).strip().lower() or default
    if normalized not in CUSTODY_LOCATIONS:
        raise ValueError("Custody location must be Binance, Cold Storage, or Unassigned.")
    return normalized


def _empty_bucket(asset_symbol: str, quote_symbol: str, custody_location: str) -> dict[str, Any]:
    return {
        "asset_symbol": asset_symbol,
        "quote_symbol": quote_symbol,
        "custody_location": custody_location,
        "quantity": 0.0,
        "cost_basis": 0.0,
        "asset_cash_flow": 0.0,
        "inventory_repair_unmanaged_quantity": 0.0,
    }


def _apply_transaction(bucket: dict[str, Any], transaction: dict[str, Any]) -> None:
    tx_type = str(transaction.get("tx_type") or "").lower()
    quantity = _as_float(transaction.get("quantity")) or 0.0
    price = _as_float(transaction.get("price"))
    fee_amount = _as_float(transaction.get("fee_amount")) or 0.0
    fee_asset = _clean_symbol(transaction.get("fee_asset"))
    asset_symbol = _clean_symbol(transaction.get("asset_symbol"))
    quote_symbol = _clean_symbol(transaction.get("quote_symbol"), default=DEFAULT_QUOTE)
    current_quantity = float(bucket["quantity"])
    current_cost = float(bucket["cost_basis"])
    managed_fraction = 1.0

    if tx_type == "buy" and transaction.get("inventory_repair_id"):
        managed = _as_float(transaction.get("inventory_repair_managed_quantity"))
        if managed is not None:
            managed = min(quantity, max(0.0, managed))
            bucket["inventory_repair_unmanaged_quantity"] += quantity - managed
            managed_fraction = managed / quantity if quantity > 0 else 0.0
            fee_amount *= managed_fraction
            quantity = managed

    if tx_type in {"buy", "deposit", "adjustment"}:
        bucket["quantity"] = current_quantity + quantity
        effective_price = price
        if effective_price is None and asset_symbol in STABLE_ASSETS and quote_symbol in STABLE_ASSETS:
            effective_price = 1.0
        if effective_price is not None:
            cost_addition = quantity * effective_price
            if fee_asset == quote_symbol:
                cost_addition += fee_amount
            bucket["cost_basis"] = current_cost + cost_addition

    elif tx_type in {"sell", "withdraw"}:
        if tx_type == "withdraw" and transaction.get("inventory_repair_reclassification"):
            bucket["inventory_repair_unmanaged_quantity"] += quantity
        average_cost = current_cost / current_quantity if current_quantity > 0 else 0.0
        next_quantity = current_quantity - quantity
        bucket["quantity"] = next_quantity
        bucket["cost_basis"] = max(0.0, current_cost - average_cost * quantity) if next_quantity > 0 else 0.0

    if asset_symbol in STABLE_ASSETS or transaction.get("spot_quote_leg") or bucket["asset_cash_flow"] is None:
        return
    if tx_type in {"buy", "sell"}:
        executed_quote = _as_float(transaction.get("executed_quote_quantity"))
        gross_quote = (
            executed_quote * managed_fraction
            if executed_quote is not None and executed_quote > 0
            else quantity * price if price is not None else None
        )
        if gross_quote is None:
            bucket["asset_cash_flow"] = None
            return
        commissions = transaction.get("commissions")
        quote_fee = _as_float(commissions.get(quote_symbol)) if isinstance(commissions, dict) else None
        if quote_fee is None:
            quote_fee = fee_amount if fee_asset == quote_symbol else 0.0
        else:
            quote_fee *= managed_fraction
        bucket["asset_cash_flow"] += (gross_quote if tx_type == "sell" else -gross_quote) - quote_fee
    elif tx_type in {"deposit", "adjustment", "withdraw"} and transaction.get("capital_effect") != "none":
        # Boundary moves carry basis; moving custody or reclassifying dust is not a cash flow.
        bucket["asset_cash_flow"] -= float(bucket["cost_basis"]) - current_cost


def _derive_buckets(
    transactions: list[dict[str, Any]],
    *,
    buckets: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    if buckets is None:
        buckets = {}
    for transaction in transactions:
        if str(transaction.get("status") or "settled").lower() != "settled":
            continue
        asset_symbol = _clean_symbol(transaction.get("asset_symbol"))
        quote_symbol = _clean_symbol(transaction.get("quote_symbol"), default=DEFAULT_QUOTE)
        if not asset_symbol:
            continue
        tx_type = str(transaction.get("tx_type") or "").lower()
        if tx_type == "custody_transfer":
            source_custody = _clean_custody(transaction.get("source_custody"))
            destination_custody = _clean_custody(transaction.get("destination_custody"))
            quantity = _as_float(transaction.get("quantity")) or 0.0
            source_key = (asset_symbol, quote_symbol, source_custody)
            destination_key = (asset_symbol, quote_symbol, destination_custody)
            source_bucket = buckets.setdefault(
                source_key,
                _empty_bucket(asset_symbol, quote_symbol, source_custody),
            )
            destination_bucket = buckets.setdefault(
                destination_key,
                _empty_bucket(asset_symbol, quote_symbol, destination_custody),
            )
            source_quantity = float(source_bucket["quantity"])
            source_cost = float(source_bucket["cost_basis"])
            average_cost = source_cost / source_quantity if source_quantity > 0 else 0.0
            moved_cost = average_cost * quantity
            source_bucket["quantity"] = source_quantity - quantity
            source_bucket["cost_basis"] = max(0.0, source_cost - moved_cost)
            destination_bucket["quantity"] = float(destination_bucket["quantity"]) + quantity
            destination_bucket["cost_basis"] = float(destination_bucket["cost_basis"]) + moved_cost
            continue
        custody_location = _clean_custody(transaction.get("custody_location"))
        key = (asset_symbol, quote_symbol, custody_location)
        bucket = buckets.setdefault(key, _empty_bucket(asset_symbol, quote_symbol, custody_location))
        _apply_transaction(bucket, transaction)
    return buckets


def _validate_nonnegative_stacks(transactions: list[dict[str, Any]]) -> None:
    for bucket in _derive_buckets(transactions).values():
        quantity = float(bucket["quantity"])
        if quantity < -0.00000001:
            asset_symbol = str(bucket["asset_symbol"])
            quote_symbol = str(bucket["quote_symbol"])
            custody_location = str(bucket["custody_location"])
            raise ValueError(
                f"This change would reduce {asset_symbol}/{quote_symbol} in {custody_location} below zero "
                f"by {abs(quantity):.8f} {asset_symbol}."
            )


def _derive_holdings(transactions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    buckets = _derive_buckets(transactions)
    warnings: list[str] = []

    aggregate_buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for bucket in buckets.values():
        quantity = float(bucket["quantity"])
        key = (str(bucket["asset_symbol"]), str(bucket["quote_symbol"]))
        aggregate = aggregate_buckets.setdefault(
            key,
            {
                "asset_symbol": key[0],
                "quote_symbol": key[1],
                "quantity": 0.0,
                "cost_basis": 0.0,
                "asset_cash_flow": 0.0,
                "inventory_repair_unmanaged_quantity": 0.0,
                "custody": {location: {"quantity": 0.0, "cost_basis": 0.0} for location in CUSTODY_LOCATIONS},
            },
        )
        if bucket["asset_cash_flow"] is None:
            aggregate["asset_cash_flow"] = None
        elif aggregate["asset_cash_flow"] is not None:
            aggregate["asset_cash_flow"] += bucket["asset_cash_flow"]
        if abs(quantity) < 1e-8:
            continue
        custody_location = str(bucket["custody_location"])
        aggregate["quantity"] += quantity
        aggregate["cost_basis"] += float(bucket["cost_basis"])
        aggregate["inventory_repair_unmanaged_quantity"] += float(bucket["inventory_repair_unmanaged_quantity"])
        aggregate["custody"][custody_location] = {
            "quantity": quantity,
            "cost_basis": float(bucket["cost_basis"]),
        }

    holdings: list[dict[str, Any]] = []
    priced_value_total = 0.0
    prices = _fetch_market_prices(
        [pair for pair, bucket in aggregate_buckets.items() if abs(bucket["quantity"]) >= 1e-8]
    )
    for bucket in aggregate_buckets.values():
        quantity = float(bucket["quantity"])
        if abs(quantity) < 0.00000001:
            continue
        asset_symbol = str(bucket["asset_symbol"])
        quote_symbol = str(bucket["quote_symbol"])
        cost_basis = float(bucket["cost_basis"])
        market_price, warning, market_price_updated_at = prices[(asset_symbol, quote_symbol)]
        if warning:
            warnings.append(warning)
        market_value = quantity * market_price if market_price is not None else None
        if market_value is not None:
            priced_value_total += market_value
        unrealized_pnl = market_value - cost_basis if market_value is not None else None
        asset_cash_flow = bucket["asset_cash_flow"]
        total_gain = market_value + asset_cash_flow if market_value is not None and asset_cash_flow is not None else None
        holdings.append(
            {
                "asset_symbol": asset_symbol,
                "quote_symbol": quote_symbol,
                "quantity": quantity,
                "average_cost": cost_basis / quantity if quantity > 0 and cost_basis > 0 else None,
                "invested_capital": cost_basis,
                "market_price": market_price,
                "market_price_updated_at": market_price_updated_at,
                "market_value": market_value,
                "total_gain": total_gain if asset_symbol not in STABLE_ASSETS else None,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pnl_pct": (unrealized_pnl / cost_basis) * 100 if unrealized_pnl is not None and cost_basis > 0 else None,
                "allocation_pct": None,
                "is_dry_powder": asset_symbol in STABLE_ASSETS,
                "custody": bucket["custody"],
                "binance_quantity": float(bucket["custody"]["binance"]["quantity"]),
                "inventory_repair_unmanaged_quantity": bucket["inventory_repair_unmanaged_quantity"],
                "cold_storage_quantity": float(bucket["custody"]["cold_storage"]["quantity"]),
                "unassigned_quantity": float(bucket["custody"]["unassigned"]["quantity"]),
            }
        )

    for holding in holdings:
        market_value = _as_float(holding.get("market_value"))
        holding["allocation_pct"] = (market_value / priced_value_total) * 100 if market_value is not None and priced_value_total > 0 else None

    holdings.sort(
        key=lambda item: (
            -(_as_float(item.get("allocation_pct")) or 0.0),
            str(item.get("asset_symbol") or ""),
        )
    )
    return holdings, warnings


def _signal_expires_at(signal: dict[str, Any]) -> int:
    return int(signal["evaluated_at_ms"]) + max(120_000, int(float(signal.get("refresh_seconds") or 0) * 3000))


def _asset_intelligence(
    holding: dict[str, Any], signal: dict[str, Any] | None, now_ms: int
) -> dict[str, Any]:
    if not holding.get("target_quantity"):
        return {"status": "no_target"}
    if not signal:
        return {"status": "unavailable"}
    if signal.get("status") != "ok":
        return {"status": "error"}
    evaluated = int(signal["evaluated_at_ms"])
    expires = _signal_expires_at(signal)
    if now_ms >= expires:
        return {"status": "stale", "evaluated_at_ms": evaluated}
    if (
        signal.get("trading_objective") != holding.get("trading_objective")
        or signal.get("minimum_holding_pct") != holding.get("minimum_holding_pct")
    ):
        return {"status": "unavailable"}
    reading = signal.get("intelligence")
    previous = signal.get("last_ready_intelligence")
    # The ticker is published before the trading pass finishes. Keep the last
    # completed verdict during that gap, but never extend its lifetime.
    if not reading and previous and now_ms < _signal_expires_at(previous):
        reading = previous["reading"]
        evaluated = int(previous["evaluated_at_ms"])
        expires = _signal_expires_at(previous)
    return {
        **(reading or {"status": "evaluating"}),
        "evaluated_at_ms": evaluated,
        "expires_at_ms": expires,
    }


def _strategy_sellable(
    holding: dict[str, Any], signal: dict[str, Any] | None, config: TreasuryStrategyConfig | None,
) -> tuple[float | None, str | None]:
    """Show usable inventory, not the size of the next tranche or a trading constraint."""
    if holding["spot_trading_state"] == "locked":
        return 0.0, holding["spot_trading_state_reason"]
    if not holding["sellable_inventory_is_exchange_verified"]:
        return None, "balance_unverified"
    if not holding["exchange_can_trade"]:
        return 0.0, "trading_unavailable"
    raw = min(holding["immediately_sellable_quantity"], holding["custody_sellable_quantity"])
    if raw <= 0:
        return 0.0, "not_sellable"
    if not signal or config is None:
        return None, "rules_pending"
    rules = signal.get("market_rules")
    price = _as_float(holding.get("market_price")) or _as_float(signal.get("current_price"))
    if not rules or not price or price <= 0:
        return None, "rules_pending"
    if rules.get("status") != "TRADING":
        return 0.0, "trading_unavailable"
    # Skipped levels stack. Test the largest opening a fresh campaign can make,
    # so a small L1 or an exhausted current campaign doesn't hide usable coins.
    opening = plan_opening_quantity(
        {"opportunity": "sell", "base_tranche_pct": sum(config.signal.base_tranches_pct)},
        holding, config=config.progression,
    )
    if not opening["eligible"]:
        return 0.0, "not_sellable"
    try:
        validate_strategy_order_candidate(
            rules, requested_quantity=opening["quantity"], market_price=price,
            side="sell", action_type="open", trading_objective=holding["trading_objective"],
            close_profit_pct=pure_rv_goal(signal.get("daily_market"), config.progression.close_profit_pct),
            estimated_fee_rate=config.progression.estimated_fee_rate,
        )
        quantity, _ = normalize_market_quantity(rules, raw)
    except BelowOrderMinimum:
        return 0.0, "sale_minimum"
    except ValueError:
        return None, "exchange_filters"
    return float(quantity), None


def _attach_spot_signal_changes(holdings: list[dict[str, Any]]) -> None:
    now_ms = int(time.time() * 1000)
    signals = {
        (str(item.get("asset_symbol") or ""), str(item.get("quote_symbol") or "")): item
        for item in list_spot_signal_snapshots(account_key=DEFAULT_ACCOUNT_KEY)
    }
    config = None
    if any(signal.get("market_rules") for signal in signals.values()):
        try:
            config = load_treasury_strategy_config()
        except (OSError, ValueError):
            pass  # Show Pending rather than use guessed campaign limits.
    for holding in holdings:
        signal = signals.get((str(holding["asset_symbol"]), str(holding["quote_symbol"])))
        holding["rolling_24h_change_pct"] = (
            _as_float(signal.get("rolling_change_pct")) if signal and signal.get("status") == "ok" else None
        )
        if not holding.get("is_dry_powder"):
            holding["intelligence"] = _asset_intelligence(holding, signal, now_ms)
            fresh = signal and signal.get("status") == "ok" and now_ms < _signal_expires_at(signal)
            holding["strategy_sellable_quantity"], holding["sale_block"] = _strategy_sellable(
                holding, signal if fresh else None, config,
            )


def _derive_owner_positions(
    transactions: list[dict[str, Any]],
    *,
    positions: dict[tuple[str, str], dict[str, float]] | None = None,
) -> dict[tuple[str, str], dict[str, float]]:
    """Project owner-funded quantity and capital independently of strategy trading."""
    if positions is None:
        positions = {}
    for transaction in transactions:
        if str(transaction.get("status") or "settled").lower() != "settled":
            continue
        tx_type = str(transaction.get("tx_type") or "").strip().lower()
        if tx_type == "custody_transfer":
            continue
        office_direction = str(transaction.get("office_transfer_direction") or "").strip().lower()
        if office_direction in {"to_office", "from_office"}:
            quote = _clean_symbol(transaction.get("quote_symbol"), default=DEFAULT_QUOTE) or DEFAULT_QUOTE
            quantity = _as_float(transaction.get("quantity")) or 0.0
            capital_flow = positions.setdefault(
                ("__TREASURY_CAPITAL__", quote),
                {
                    "quantity": 0.0,
                    "basis": 0.0,
                    "manual_realized_gain": 0.0,
                    "manual_realized_cost_basis": 0.0,
                    "reconciliation_quantity": 0.0,
                    "reconciliation_basis": 0.0,
                },
            )
            capital_flow["basis"] += quantity if office_direction == "from_office" else -quantity
            continue
        capital_effect = str(transaction.get("capital_effect") or "").strip().lower()
        source = str(transaction.get("source") or "manual").strip().lower()
        if capital_effect == "none" or source == "binance_strategy" or transaction.get("swing_id"):
            continue
        asset = _clean_symbol(transaction.get("asset_symbol"))
        quote = _clean_symbol(transaction.get("quote_symbol"), default=DEFAULT_QUOTE) or DEFAULT_QUOTE
        quantity = _as_float(transaction.get("quantity")) or 0.0
        price = _as_float(transaction.get("price"))
        if price is None and asset in STABLE_ASSETS and quote in STABLE_ASSETS:
            price = 1.0
        key = (asset, quote)
        bucket = positions.setdefault(
            key,
            {
                "quantity": 0.0,
                "basis": 0.0,
                "manual_realized_gain": 0.0,
                "manual_realized_cost_basis": 0.0,
                "reconciliation_quantity": 0.0,
                "reconciliation_basis": 0.0,
            },
        )
        is_standalone_manual_spot = (
            source == "binance_manual"
            and not transaction.get("swing_id")
            and not transaction.get("spot_quote_leg")
        )
        reconciliation_role = str(transaction.get("reconciliation_role") or "").strip().lower()
        if is_standalone_manual_spot and reconciliation_role == "duplicate-buy" and tx_type == "buy":
            reconciliation_basis = quantity * (price or 0.0)
            if _clean_symbol(transaction.get("fee_asset")) == quote:
                reconciliation_basis += _as_float(transaction.get("fee_amount")) or 0.0
            bucket["quantity"] += quantity
            bucket["basis"] += reconciliation_basis
            bucket["reconciliation_quantity"] += quantity
            bucket["reconciliation_basis"] += reconciliation_basis
            continue
        if is_standalone_manual_spot and reconciliation_role == "corrective-sell" and tx_type == "sell":
            reconciliation_quantity = bucket["reconciliation_quantity"]
            if quantity > reconciliation_quantity + 1e-8:
                raise ValueError("A corrective SELL exceeds its reconciled duplicate BUY lot.")
            average_basis = (
                bucket["reconciliation_basis"] / reconciliation_quantity
                if reconciliation_quantity > 0
                else 0.0
            )
            removed_basis = quantity * average_basis
            executed_quote = _as_float(transaction.get("executed_quote_quantity"))
            if executed_quote is None:
                executed_quote = quantity * price if price is not None else 0.0
            commissions = (
                transaction.get("commissions")
                if isinstance(transaction.get("commissions"), dict)
                else {}
            )
            quote_fee = _as_float(commissions.get(quote))
            if quote_fee is None and _clean_symbol(transaction.get("fee_asset")) == quote:
                quote_fee = _as_float(transaction.get("fee_amount"))
            net_quote = max(0.0, executed_quote - (quote_fee or 0.0))
            bucket["quantity"] = max(0.0, bucket["quantity"] - quantity)
            bucket["basis"] = max(0.0, bucket["basis"] - removed_basis)
            bucket["reconciliation_quantity"] = max(0.0, reconciliation_quantity - quantity)
            bucket["reconciliation_basis"] = max(
                0.0,
                bucket["reconciliation_basis"] - removed_basis,
            )
            bucket["manual_realized_gain"] += net_quote - removed_basis
            bucket["manual_realized_cost_basis"] += removed_basis
            continue
        if is_standalone_manual_spot and tx_type == "sell":
            average_basis = bucket["basis"] / bucket["quantity"] if bucket["quantity"] > 0 else 0.0
            removed_quantity = min(quantity, bucket["quantity"])
            removed_basis = removed_quantity * average_basis
            executed_quote = _as_float(transaction.get("executed_quote_quantity"))
            if executed_quote is None:
                executed_quote = quantity * price if price is not None else 0.0
            commissions = (
                transaction.get("commissions")
                if isinstance(transaction.get("commissions"), dict)
                else {}
            )
            quote_fee = _as_float(commissions.get(quote))
            if quote_fee is None and _clean_symbol(transaction.get("fee_asset")) == quote:
                quote_fee = _as_float(transaction.get("fee_amount"))
            net_quote = max(0.0, executed_quote - (quote_fee or 0.0))
            attributed_quote = net_quote * removed_quantity / quantity if quantity > 0 else 0.0
            bucket["quantity"] = max(0.0, bucket["quantity"] - removed_quantity)
            bucket["basis"] = max(0.0, bucket["basis"] - removed_basis)
            bucket["manual_realized_gain"] += attributed_quote - removed_basis
            bucket["manual_realized_cost_basis"] += removed_basis
            continue
        is_contribution = capital_effect == "contribution" or (
            not capital_effect and tx_type in {"buy", "deposit", "adjustment"}
        )
        if is_contribution and price is not None:
            basis = quantity * price
            if _clean_symbol(transaction.get("fee_asset")) == quote:
                basis += _as_float(transaction.get("fee_amount")) or 0.0
            bucket["quantity"] += quantity
            bucket["basis"] += basis
        elif tx_type == "withdraw" or capital_effect == "withdrawal":
            average_basis = bucket["basis"] / bucket["quantity"] if bucket["quantity"] > 0 else 0.0
            removed_quantity = min(quantity, bucket["quantity"])
            bucket["quantity"] = max(0.0, bucket["quantity"] - removed_quantity)
            bucket["basis"] = max(0.0, bucket["basis"] - removed_quantity * average_basis)
    return positions


def _external_capital_transactions(transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        transaction
        for transaction in transactions
        if str(transaction.get("source") or "manual").strip().lower() != "binance_manual"
    ]


def _derive_invested_capital(transactions: list[dict[str, Any]]) -> float:
    """Return owner capital crossing the Treasury boundary, excluding internal Spot trades."""
    external_positions = _derive_owner_positions(_external_capital_transactions(transactions))
    return max(0.0, sum(position["basis"] for position in external_positions.values()))


def _swing_economics_by_id(
    swings: list[dict[str, Any]],
    holdings: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    market_price_by_asset = {
        (str(holding["asset_symbol"]), str(holding["quote_symbol"])): _as_float(holding.get("market_price"))
        for holding in holdings
    }
    executions_by_swing = list_spot_swing_executions_bulk(
        [str(swing["swing_id"]) for swing in swings]
    )
    return {
        str(swing["swing_id"]): calculate_swing_economics(
            swing,
            executions_by_swing[str(swing["swing_id"])],
            current_price=market_price_by_asset.get(
                (str(swing["asset_symbol"]), str(swing["quote_symbol"]))
            ),
        )
        for swing in swings
    }


def _reserved_quote_by_asset(
    swings: list[dict[str, Any]],
    economics_by_swing: dict[str, dict[str, Any]],
) -> dict[str, float]:
    reserved_by_asset: dict[str, float] = {}
    for swing in swings:
        if swing.get("status") == "closed" or swing.get("origin_side") != "sell":
            continue
        economics = economics_by_swing[str(swing["swing_id"])]
        quote_fees = (
            _as_float((economics.get("fees_by_asset") or {}).get(swing.get("quote_symbol"))) or 0.0
        )
        net_quote = (
            (_as_float(economics.get("opening_quote_quantity")) or 0.0)
            - (_as_float(economics.get("closing_quote_quantity")) or 0.0)
            - quote_fees
        )
        if net_quote > 0:
            asset = str(swing["asset_symbol"])
            reserved_by_asset[asset] = reserved_by_asset.get(asset, 0.0) + net_quote
    return reserved_by_asset


def _attach_asset_performance(
    holdings: list[dict[str, Any]],
    *,
    owner_positions: dict[tuple[str, str], dict[str, float]],
    swings: list[dict[str, Any]],
    economics_by_swing: dict[str, dict[str, Any]],
    accumulations: list[dict[str, Any]] | None = None,
) -> float:
    performance_by_asset: dict[tuple[str, str], dict[str, float]] = {}
    realized_bargain_cash_gain = 0.0
    for swing in swings:
        key = (str(swing["asset_symbol"]), str(swing["quote_symbol"]))
        performance = performance_by_asset.setdefault(
            key,
            {
                "accumulated_asset_quantity": 0.0,
                "accumulated_cash_gain": 0.0,
                "open_bargain_count": 0,
                "open_bargain_pnl": 0.0,
                "reserve_deployment_asset_quantity": 0.0,
                "reserve_deployment_quote_cost": 0.0,
            },
        )
        economics = economics_by_swing[str(swing["swing_id"])]
        if economics.get("status") == "closed":
            cash_gain = _as_float(economics.get("realized_cash_gain_quote")) or 0.0
            performance["accumulated_cash_gain"] += cash_gain
            performance["accumulated_asset_quantity"] += (
                _as_float(economics.get("realized_net_asset_change")) or 0.0
            )
            if key[1] == DEFAULT_QUOTE:
                realized_bargain_cash_gain += cash_gain
            continue
        performance["open_bargain_count"] += 1
        performance["open_bargain_pnl"] += (
            (_as_float(economics.get("realized_pnl_quote")) or 0.0)
            + (_as_float(economics.get("unrealized_pnl_quote")) or 0.0)
        )

    for accumulation in accumulations or []:
        key = (str(accumulation["asset_symbol"]), str(accumulation["quote_symbol"]))
        performance = performance_by_asset.setdefault(
            key,
            {
                "accumulated_asset_quantity": 0.0,
                "accumulated_cash_gain": 0.0,
                "open_bargain_count": 0,
                "open_bargain_pnl": 0.0,
                "reserve_deployment_asset_quantity": 0.0,
                "reserve_deployment_quote_cost": 0.0,
            },
        )
        performance["reserve_deployment_asset_quantity"] += (
            _as_float(accumulation.get("applied_gain_quantity")) or 0.0
        )
        performance["reserve_deployment_quote_cost"] += (
            _as_float(accumulation.get("deployed_quote_quantity")) or 0.0
        )

    for holding in holdings:
        if bool(holding.get("is_dry_powder")):
            holding["open_bargain_count"] = 0
            continue
        key = (str(holding["asset_symbol"]), str(holding["quote_symbol"]))
        owner = owner_positions.get(
            key,
            {
                "quantity": 0.0,
                "basis": 0.0,
                "manual_realized_gain": 0.0,
                "manual_realized_cost_basis": 0.0,
            },
        )
        performance = performance_by_asset.get(
            key,
            {
                "accumulated_asset_quantity": 0.0,
                "accumulated_cash_gain": 0.0,
                "open_bargain_count": 0,
                "open_bargain_pnl": 0.0,
                "reserve_deployment_asset_quantity": 0.0,
                "reserve_deployment_quote_cost": 0.0,
            },
        )
        initial_quantity = float(owner["quantity"])
        initial_capital = float(owner["basis"])
        manual_realized_gain = float(owner.get("manual_realized_gain") or 0.0)
        manual_realized_cost_basis = float(owner.get("manual_realized_cost_basis") or 0.0)
        performance_capital = initial_capital + manual_realized_cost_basis
        accumulated_asset = float(performance["accumulated_asset_quantity"])
        accumulated_cash = float(performance["accumulated_cash_gain"])
        open_bargain_count = int(performance["open_bargain_count"])
        open_bargain_pnl = float(performance["open_bargain_pnl"])
        reserve_deployment_asset = (float(performance["reserve_deployment_asset_quantity"])
                                    + (holding.get("recovery") or {}).get("accumulation",0.))
        reserve_deployment_cost = float(performance["reserve_deployment_quote_cost"])
        settled_quantity = max(
            0.0,
            initial_quantity + accumulated_asset + reserve_deployment_asset,
        )
        market_price = _as_float(holding.get("market_price"))
        market_gain = (
            settled_quantity * market_price - initial_capital - reserve_deployment_cost
            if market_price is not None
            else None
        )
        manual_market_gain = _manual_position_market_gain(owner, market_price)
        reserve_deployment_pnl = (
            reserve_deployment_asset * market_price - reserve_deployment_cost if market_price is not None else None
        )
        closed_bargain_asset_mark = accumulated_asset * market_price if market_price is not None else None
        floating_gain = (
            market_gain + accumulated_cash + manual_realized_gain
            if market_gain is not None
            else None
        )
        total_gain = _as_float(holding.get("total_gain"))
        holding.update(
            {
                "initial_quantity": initial_quantity,
                "initial_capital": initial_capital,
                "performance_capital": performance_capital,
                "manual_realized_gain": manual_realized_gain,
                "manual_realized_cost_basis": manual_realized_cost_basis,
                "manual_entry_cost": initial_capital / initial_quantity if initial_quantity > 1e-8 else None,
                "target_holdings_gain": manual_market_gain,
                "accumulated_asset_quantity": accumulated_asset,
                "reserve_deployment_asset_quantity": reserve_deployment_asset,
                "reserve_deployment_quote_cost": reserve_deployment_cost,
                "reserve_deployment_pnl": reserve_deployment_pnl,
                "closed_bargain_asset_mark": closed_bargain_asset_mark,
                "accumulated_cash_gain": accumulated_cash,
                "open_bargain_count": open_bargain_count,
                "open_bargain_pnl": open_bargain_pnl,
                "bargains_total_gain": (
                    open_bargain_pnl + accumulated_cash + closed_bargain_asset_mark + reserve_deployment_pnl
                    if closed_bargain_asset_mark is not None and reserve_deployment_pnl is not None
                    else None
                ),
                "settled_quantity": settled_quantity,
                "market_gain": market_gain,
                "floating_gain": floating_gain,
                "total_gain_pct": (
                    total_gain / performance_capital * 100.0
                    if total_gain is not None and performance_capital > 0
                    else None
                ),
            }
        )
    return realized_bargain_cash_gain


def _manual_position_market_gain(position: dict[str, float], price: float | None) -> float | None:
    if position["quantity"] <= 1e-8:
        return 0.0
    return position["quantity"] * price - position["basis"] if price is not None else None


def _manual_target_market_gain(
    owner_positions: dict[tuple[str, str], dict[str, float]],
    holdings: list[dict[str, Any]],
) -> float | None:
    targets = {
        pair: position
        for pair, position in owner_positions.items()
        if pair[0] not in STABLE_ASSETS and position["quantity"] > 1e-8
    }
    prices = {
        (str(holding["asset_symbol"]), str(holding["quote_symbol"])): _as_float(holding.get("market_price"))
        for holding in holdings
    }
    # An open Bargain can temporarily leave the entire manual target outside the Stack.
    prices.update({
        pair: result[0]
        for pair, result in _fetch_market_prices([pair for pair in targets if pair not in prices]).items()
    })
    gain = 0.0
    for pair, position in targets.items():
        position_gain = _manual_position_market_gain(position, prices[pair])
        if position_gain is None:
            return None
        gain += position_gain
    return gain


def _summary_from_holdings(
    holdings: list[dict[str, Any]],
    *,
    invested_capital: float,
    realized_bargain_cash_gain: float,
    open_swings: list[dict[str, Any]],
    economics_by_swing: dict[str, dict[str, Any]],
    fee_fuel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fuel_value = (fee_fuel or {}).get("book_value_quote", 0.0)
    fuel_manual_fees = (fee_fuel or {}).get("manual_fees_quote", 0.0)
    fuel_fees = fuel_manual_fees + (fee_fuel or {}).get("strategy_fees_quote", 0.0)
    total_value = sum(_as_float(holding.get("market_value")) or 0.0 for holding in holdings) + fuel_value
    total_gain = total_value - invested_capital
    dry_powder = sum(
        _as_float(holding.get("market_value")) or 0.0
        for holding in holdings
        if bool(holding.get("is_dry_powder"))
    )
    managed_holdings = [holding for holding in holdings if not bool(holding.get("is_dry_powder"))]
    assets_at_market = sum(
        _as_float(holding.get("market_value")) or 0.0
        for holding in managed_holdings
    )
    asset_total_gain = sum(
        _as_float(holding.get("total_gain")) or 0.0
        for holding in managed_holdings
    )
    held_asset_cash_gain = sum(
        _as_float(holding.get("accumulated_cash_gain")) or 0.0
        for holding in managed_holdings
    )
    closed_bargain_asset_mark = sum(
        _as_float(holding.get("closed_bargain_asset_mark")) or 0.0
        for holding in managed_holdings
    )
    open_bargain_pnl = sum(
        _as_float(holding.get("open_bargain_pnl")) or 0.0
        for holding in managed_holdings
    )
    reserve_deployment_pnl = sum(
        _as_float(holding.get("reserve_deployment_pnl")) or 0.0
        for holding in managed_holdings
    )
    realized_manual_gain = sum(
        _as_float(holding.get("manual_realized_gain")) or 0.0
        for holding in managed_holdings
    )
    bargains_total_gain = (
        open_bargain_pnl
        + closed_bargain_asset_mark
        + realized_bargain_cash_gain
        + reserve_deployment_pnl
    )
    hodl_component_gain = total_gain - bargains_total_gain - realized_manual_gain + fuel_fees
    asset_market_and_open_gain = (
        asset_total_gain - held_asset_cash_gain - realized_manual_gain
    )
    other_treasury_gain = total_gain - asset_total_gain
    hodl_prices_complete = all(holding.get("market_price") is not None for holding in managed_holdings)
    hodl_gain = (
        sum(
            (_as_float(holding.get("initial_quantity")) or 0.0)
            * float(holding["market_price"])
            - (_as_float(holding.get("initial_capital")) or 0.0)
            for holding in managed_holdings
        )
        if hodl_prices_complete
        else None
    )
    reserved_by_asset = _reserved_quote_by_asset(open_swings, economics_by_swing)
    total_reserved_quote = sum(reserved_by_asset.values())
    committed_reserve = min(dry_powder, total_reserved_quote)
    available_reserve = max(0.0, dry_powder - committed_reserve)
    cash_policy = load_portfolio_cash_policy(account_key=DEFAULT_ACCOUNT_KEY)
    retention_pct = min(100.0, max(0.0, _as_float(cash_policy.get("free_cash_retention_pct")) or 0.0))
    accrued_retained = max(0.0, _as_float(cash_policy.get("retained_quote_balance")) or 0.0)
    retained_reserve = min(available_reserve, accrued_retained)
    spendable_reserve = max(0.0, available_reserve - retained_reserve)
    largest = max(holdings, key=lambda item: _as_float(item.get("market_value")) or 0.0, default=None)
    price_timestamps = [
        str(holding["market_price_updated_at"])
        for holding in holdings
        if holding.get("market_price") is not None and holding.get("market_price_updated_at")
    ]
    return {
        "total_value": total_value,
        "total_value_day_change": None,
        "total_value_day_change_pct": None,
        "invested_capital": invested_capital,
        "total_gain": total_gain,
        "total_gain_pct": (total_gain / invested_capital) * 100 if invested_capital > 0 else None,
        "assets_at_market": assets_at_market,
        "asset_total_gain": asset_total_gain,
        "asset_market_and_open_gain": asset_market_and_open_gain,
        "bargains_total_gain": bargains_total_gain,
        "hodl_component_gain": hodl_component_gain,
        "open_bargain_pnl": open_bargain_pnl,
        "reserve_deployment_pnl": reserve_deployment_pnl,
        "closed_bargain_asset_mark": closed_bargain_asset_mark,
        "realized_bargain_cash_gain": realized_bargain_cash_gain,
        "realized_accumulated_cash": realized_bargain_cash_gain,
        "realized_manual_gain": realized_manual_gain,
        "other_treasury_gain": other_treasury_gain,
        "hodl_gain": hodl_gain,
        "strategy_vs_hodl": (
            total_gain - hodl_gain - realized_manual_gain + fuel_manual_fees if hodl_gain is not None else None
        ),
        "unrealized_pnl": total_gain,
        "unrealized_pnl_pct": (total_gain / invested_capital) * 100 if invested_capital > 0 else None,
        "vault_reserve": dry_powder,
        "vault_reserve_pct": (dry_powder / total_value) * 100 if total_value > 0 else None,
        "dry_powder": dry_powder,
        "dry_powder_pct": (dry_powder / total_value) * 100 if total_value > 0 else None,
        "vault_reserve_available": available_reserve,
        "vault_reserve_committed": committed_reserve,
        "vault_reserve_commitments_by_asset": [
            {"asset_symbol": asset, "reserved_quote": amount}
            for asset, amount in sorted(reserved_by_asset.items(), key=lambda item: (-item[1], item[0]))
        ],
        "vault_reserve_commitment_shortfall": max(0.0, total_reserved_quote - dry_powder),
        "vault_reserve_retained": retained_reserve,
        "vault_reserve_retained_accrued": accrued_retained,
        "vault_reserve_spendable": spendable_reserve,
        "free_cash_retention_pct": retention_pct,
        "largest_position": largest,
        "holding_count": len(holdings),
        "prices_updated_at": min(price_timestamps) if price_timestamps else None,
    }


def _attach_asset_policies(holdings: list[dict[str, Any]]) -> None:
    managed_holdings = [holding for holding in holdings if not bool(holding.get("is_dry_powder"))]
    policies = ensure_portfolio_asset_policies(
        [
            {
                "asset_symbol": holding["asset_symbol"],
                "quote_symbol": holding["quote_symbol"],
                "target_quantity": holding["quantity"],
                "minimum_holding_pct": 100.0,
            }
            for holding in managed_holdings
        ],
        account_key=DEFAULT_ACCOUNT_KEY,
    )
    policy_by_asset = {
        (str(policy["asset_symbol"]), str(policy["quote_symbol"])): policy
        for policy in policies
    }
    for holding in holdings:
        if bool(holding.get("is_dry_powder")):
            holding.update(
                {
                    "target_quantity": None,
                    "minimum_holding_pct": None,
                    "trading_objective": None,
                    "protected_floor_quantity": 0.0,
                    "protected_holding_quantity": 0.0,
                    "amount_above_protected_floor": 0.0,
                    "amount_below_protected_floor": 0.0,
                    "policy_sellable_quantity": 0.0,
                    "custody_sellable_quantity": 0.0,
                    "immediately_sellable_quantity": 0.0,
                    "sellable_inventory_is_exchange_verified": False,
                    "target_delta_quantity": None,
                    "target_delta_pct": None,
                }
            )
            continue
        policy = policy_by_asset.get((holding["asset_symbol"], holding["quote_symbol"]))
        holding["target_quantity"] = _as_float(policy.get("target_quantity")) if policy else holding["quantity"]
        holding["minimum_holding_pct"] = _as_float(policy.get("minimum_holding_pct")) if policy else 100.0
        holding["trading_objective"] = policy.get("trading_objective") if policy else None
        _attach_inventory_state(holding)


def _attach_inventory_state(holding: dict[str, Any]) -> None:
    current_quantity = max(0.0, _as_float(holding.get("quantity")) or 0.0)
    target_quantity = max(0.0, _as_float(holding.get("target_quantity")) or 0.0)
    minimum_holding_pct = min(100.0, max(0.0, _as_float(holding.get("minimum_holding_pct")) or 0.0))
    binance_quantity = max(0.0, _as_float(holding.get("binance_quantity")) or 0.0)
    policy = calculate_spot_inventory_policy(
        current_quantity=current_quantity,
        target_quantity=target_quantity,
        minimum_holding_pct=minimum_holding_pct,
        binance_quantity=binance_quantity,
    )

    holding.update(
        {
            "protected_floor_quantity": policy["protected_floor_quantity"],
            "protected_holding_quantity": policy["protected_holding_quantity"],
            "amount_above_protected_floor": policy["amount_above_protected_floor"],
            "amount_below_protected_floor": policy["amount_below_protected_floor"],
            "policy_sellable_quantity": policy["policy_sellable_quantity"],
            "custody_sellable_quantity": policy["custody_sellable_quantity"],
            "immediately_sellable_quantity": 0.0,
            "sellable_inventory_is_exchange_verified": False,
            "target_delta_quantity": policy["target_delta_quantity"],
            "target_delta_pct": policy["target_delta_pct"],
        }
    )


def _load_spot_exchange_state() -> dict[str, Any]:
    snapshot = load_exchange_account_snapshot(venue="binance", account_type="spot")
    if snapshot is None:
        return {
            "venue": "binance",
            "account_type": "spot",
            "status": "unavailable",
            "captured_at": None,
            "last_attempt_at": None,
            "age_seconds": None,
            "is_stale": True,
            "is_balance_verified": False,
            "can_trade": None,
            "error": None,
            "balances": [],
            "usdt_free": None,
            "usdt_locked": None,
            "spot_execution_enabled": _spot_execution_enabled(),
            "treasury_transfer_enabled": treasury_transfer_enabled(),
        }

    captured_at_ms = _as_float(snapshot.get("captured_at_ms"))
    age_seconds = (
        max(0.0, time.time() - captured_at_ms / 1000.0)
        if captured_at_ms is not None
        else None
    )
    is_stale = age_seconds is None or age_seconds > SPOT_BALANCE_STALE_AFTER_SECONDS
    status = str(snapshot.get("status") or "unavailable")
    last_attempt_at_ms = _as_float(snapshot.get("last_attempt_at_ms"))
    balances = snapshot.get("balances") if isinstance(snapshot.get("balances"), list) else []
    balance_by_asset = {
        str(balance.get("asset_symbol") or "").upper(): balance
        for balance in balances
        if isinstance(balance, dict)
    }
    usdt = balance_by_asset.get("USDT")
    return {
        "venue": "binance",
        "account_type": "spot",
        "status": status,
        "captured_at": (
            datetime.fromtimestamp(captured_at_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            if captured_at_ms is not None
            else None
        ),
        "last_attempt_at": (
            datetime.fromtimestamp(last_attempt_at_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            if last_attempt_at_ms is not None
            else None
        ),
        "age_seconds": age_seconds,
        "is_stale": is_stale,
        "is_balance_verified": status == "ok" and not is_stale,
        "can_trade": snapshot.get("can_trade"),
        "error": snapshot.get("error"),
        "balances": balances,
        "usdt_free": _as_float(usdt.get("free")) if isinstance(usdt, dict) else 0.0,
        "usdt_locked": _as_float(usdt.get("locked")) if isinstance(usdt, dict) else 0.0,
        "spot_execution_enabled": _spot_execution_enabled(),
        "treasury_transfer_enabled": treasury_transfer_enabled(),
    }


def _attach_exchange_state(holdings: list[dict[str, Any]], exchange: dict[str, Any]) -> None:
    balance_by_asset = {
        str(balance.get("asset_symbol") or "").upper(): balance
        for balance in exchange.get("balances", [])
        if isinstance(balance, dict)
    }
    balance_verified = bool(exchange.get("is_balance_verified"))
    can_trade = exchange.get("can_trade") is True
    execution_enabled = bool(exchange.get("spot_execution_enabled"))
    for holding in holdings:
        asset_symbol = str(holding.get("asset_symbol") or "").upper()
        exchange_balance = balance_by_asset.get(asset_symbol, {})
        exchange_free = _as_float(exchange_balance.get("free")) or 0.0
        exchange_locked = _as_float(exchange_balance.get("locked")) or 0.0
        exchange_total = exchange_free + exchange_locked
        recorded_binance = _as_float(holding.get("binance_quantity")) or 0.0
        variance = exchange_total - recorded_binance
        repair_surplus = min(max(0.0, variance), holding.get("inventory_repair_unmanaged_quantity", 0.0))
        policy_sellable = _as_float(holding.get("policy_sellable_quantity")) or 0.0
        minimum_holding_pct = _as_float(holding.get("minimum_holding_pct"))
        eligible, reason = spot_policy_eligibility(holding, execution_enabled=execution_enabled)
        if execution_enabled and (holding.get("is_dry_powder") or minimum_holding_pct is None):
            eligible, reason = False, "not_policy_managed"
        holding.update(
            {
                "exchange_binance_free_quantity": exchange_free,
                "exchange_binance_locked_quantity": exchange_locked,
                "exchange_binance_total_quantity": exchange_total,
                "binance_custody_variance": variance,
                "binance_repair_surplus_quantity": repair_surplus if balance_verified else 0.0,
                "binance_unexplained_custody_variance": variance - repair_surplus,
                "sellable_inventory_is_exchange_verified": balance_verified,
                "immediately_sellable_quantity": (
                    min(policy_sellable, exchange_free)
                    if execution_enabled and balance_verified and can_trade
                    else 0.0
                ),
                "exchange_can_trade": can_trade,
                "spot_trading_state": "unlocked" if eligible else "locked",
                "spot_trading_state_reason": "policy_allows_trading" if eligible else reason,
            }
        )


PORTFOLIO_TRANSACTION_PAGE_SIZE = 5
PORTFOLIO_TIMELINE_DAYS = 180
UTC_DAY_MS = 86_400_000


def _portfolio_day_boundary(now_ms: int) -> tuple[str, int]:
    current = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    day_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    return current.date().isoformat(), int(day_start.timestamp() * 1000)


def _bargain_count_day_changes(
    swings: list[dict[str, Any]],
    economics_by_swing: dict[str, dict[str, Any]],
    *,
    now_ms: int,
) -> dict[str, int]:
    _, day_start_ms = _portfolio_day_boundary(now_ms)

    def occurred_today(value: Any) -> bool:
        try:
            timestamp_ms = int(value)
        except (TypeError, ValueError):
            return False
        return day_start_ms <= timestamp_ms <= now_ms

    opened_count = sum(1 for swing in swings if occurred_today(swing.get("opened_at_ms")))
    closed_count = sum(
        1
        for swing in swings
        if economics_by_swing.get(str(swing.get("swing_id")), {}).get("status") == "closed"
        and occurred_today(swing.get("closed_at_ms"))
    )
    return {
        "open_swing_count_day_change": opened_count - closed_count,
        "closed_swing_count_day_change": closed_count,
        "total_swing_count_day_change": opened_count,
    }


def _attach_bargain_timeline_counts(
    timeline: list[dict[str, Any]],
    swings: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[dict[str, Any]]:
    opened = sorted(int(s.get("opened_at_ms") or 0) for s in swings)
    # A close only counts once both timestamps are within the cutoff.
    closed = sorted(max(int(s.get("opened_at_ms") or 0), int(s["closed_at_ms"]))
                    for s in swings if s.get("closed_at_ms") is not None)
    enriched: list[dict[str, Any]] = []
    for point in timeline:
        try:
            day_start = datetime.strptime(str(point.get("snapshot_date")), "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
        except (TypeError, ValueError):
            cutoff_ms = min(int(point.get("captured_at_ms") or now_ms), now_ms)
        else:
            cutoff_ms = min(int(day_start.timestamp() * 1000) + UTC_DAY_MS - 1, now_ms)

        closed_count = bisect_right(closed, cutoff_ms)
        total_count = bisect_right(opened, cutoff_ms)
        enriched.append(
            {
                **point,
                "open_bargain_count": total_count - closed_count,
                "closed_bargain_count": closed_count,
                "total_bargain_count": total_count,
            }
        )
    return enriched


def _bargain_flow(
    swings: list[dict[str, Any]], *, now_ms: int,
) -> dict[str, Any]:
    today = now_ms // UTC_DAY_MS
    events: list[tuple[int, int | None]] = []
    for swing in swings:
        opened = swing.get("opened_at_ms")
        if opened is None or opened > now_ms:
            continue
        closed = swing.get("closed_at_ms")
        events.append((
            opened // UTC_DAY_MS,
            closed // UTC_DAY_MS if closed is not None and opened <= closed <= now_ms else None,
        ))

    def period(start_day: int, bucket_days: int) -> dict[str, Any]:
        if not events:
            return {"bucket_days": bucket_days, "buckets": []}
        counts = [[0, 0] for _ in range((today - start_day) // bucket_days + 1)]
        active = 0
        for opened, closed in events:
            if opened < start_day:
                active += 1
            else:
                counts[(opened - start_day) // bucket_days][0] += 1
            if closed is not None:
                if closed < start_day:
                    active -= 1
                else:
                    counts[(closed - start_day) // bucket_days][1] += 1

        def iso_date(day: int) -> str:
            return datetime.fromtimestamp(day * 86_400, tz=timezone.utc).date().isoformat()

        buckets = []
        for index, (opened_count, closed_count) in enumerate(counts):
            active += opened_count - closed_count
            start = start_day + index * bucket_days
            end = min(today, start + bucket_days - 1)
            buckets.append({
                "start_date": iso_date(start),
                "end_date": iso_date(end),
                "opened_count": opened_count,
                "closed_count": closed_count,
                "active_count": active,
            })
        return {"bucket_days": bucket_days, "buckets": buckets}

    first_day = min((opened for opened, _ in events), default=today)
    first_weekday = datetime.fromtimestamp(first_day * 86_400, tz=timezone.utc).weekday()
    first_monday = first_day - first_weekday
    return {"recent": period(today - 6, 1), "history": period(first_monday, 7)}


def _recover_hodl_edge(
    point: dict[str, Any],
    buckets: dict[tuple[str, str, str], dict[str, Any]],
    owners: dict[tuple[str, str], dict[str, float]],
    external_owners: dict[tuple[str, str], dict[str, float]],
) -> float | None:
    invested_capital = max(0.0, sum(owner["basis"] for owner in external_owners.values()))
    if not math.isclose(invested_capital, point["invested_capital"], rel_tol=0.0, abs_tol=1e-6):
        return None

    quantities: dict[tuple[str, str], float] = {}
    for (asset, quote, _), bucket in buckets.items():
        quantity = float(bucket["quantity"])
        if abs(quantity) >= 1e-8:
            key = (asset, quote)
            quantities[key] = quantities.get(key, 0.0) + quantity
    pairs: dict[str, tuple[str, str]] = {}
    for (asset, quote), quantity in quantities.items():
        if abs(quantity) < 1e-8:
            continue
        if asset in pairs:
            return None
        pairs[asset] = (asset, quote)

    marks: dict[str, float] = {}
    for holding in point["holdings"]:
        if not isinstance(holding, dict) or not isinstance(holding.get("asset_symbol"), str):
            return None
        asset = holding["asset_symbol"]
        market_value = _as_float(holding.get("market_value"))
        if asset in marks or market_value is None or not math.isfinite(market_value):
            return None
        marks[asset] = market_value
    if marks.keys() != pairs.keys() or not math.isclose(
        sum(marks.values()), point["total_value"], rel_tol=0.0, abs_tol=1e-6,
    ):
        return None

    strategy_gain = point["unrealized_pnl"]
    for asset, (base, quote) in pairs.items():
        key = (base, quote)
        quantity = quantities[key]
        if asset in STABLE_ASSETS:
            if quote in STABLE_ASSETS and not math.isclose(marks[asset], quantity, rel_tol=0.0, abs_tol=1e-6):
                return None
            continue
        market_price = marks[asset] / quantity
        if not math.isfinite(market_price) or market_price <= 0:
            return None
        if (owner := owners.get(key)) is not None:
            strategy_gain -= owner["quantity"] * market_price - owner["basis"]
            strategy_gain -= owner["manual_realized_gain"]
    return strategy_gain if math.isfinite(strategy_gain) else None


def _historical_hodl_edges(
    timeline: list[dict[str, Any]],
    transactions: list[dict[str, Any]],
) -> dict[str, float]:
    missing = [
        point for point in timeline
        if point.get("strategy_vs_hodl_excludes_manual") is not True and point.get("holdings")
    ]
    if not missing:
        return {}

    # A backdated entry was only visible after it was recorded, but must be applied in ledger order.
    recorded = sorted(range(len(transactions)), key=lambda index: transactions[index]["created_at_ms"])
    edges: dict[str, float] = {}
    visible = applied = latest_update_ms = 0
    last_applied_index = -1
    buckets = {}
    owners = {}
    external_owners = {}
    for point in missing:
        cutoff = point["captured_at_ms"]
        while visible < len(recorded):
            transaction = transactions[recorded[visible]]
            if transaction["created_at_ms"] > cutoff:
                break
            latest_update_ms = max(latest_update_ms, transaction["updated_at_ms"])
            visible += 1
        if latest_update_ms > cutoff:
            # The current ledger does not tell us the earlier state of an edited entry.
            continue

        new_indices = sorted(recorded[applied:visible])
        if new_indices:
            if new_indices[0] < last_applied_index:
                new_indices = sorted(recorded[:visible])
                buckets, owners, external_owners = {}, {}, {}
            batch = [transactions[index] for index in new_indices]
            try:
                _derive_buckets(batch, buckets=buckets)
                _derive_owner_positions(batch, positions=owners)
                _derive_owner_positions(_external_capital_transactions(batch), positions=external_owners)
            except ValueError:
                applied, last_applied_index = 0, -1
                buckets, owners, external_owners = {}, {}, {}
                continue
            applied = visible
            last_applied_index = new_indices[-1]

        edge = _recover_hodl_edge(point, buckets, owners, external_owners)
        if edge is not None:
            edges[point["snapshot_date"]] = edge
    return edges


def _portfolio_timeline(
    summary: dict[str, Any],
    holdings: list[dict[str, Any]],
    swings: list[dict[str, Any]],
    warnings: list[str],
    transactions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    captured_at = datetime.now(timezone.utc)
    captured_at_ms = int(captured_at.timestamp() * 1000)
    snapshot_date, day_start_ms = _portfolio_day_boundary(captured_at_ms)
    existing_timeline = list_portfolio_daily_snapshots(
        account_key=DEFAULT_ACCOUNT_KEY,
        limit=PORTFOLIO_TIMELINE_DAYS,
    )
    today_snapshot = next(
        (point for point in existing_timeline if point.get("snapshot_date") == snapshot_date),
        None,
    )
    day_open_total = _as_float((today_snapshot or {}).get("day_open_total_value"))
    if day_open_total is None:
        previous_points = [
            point
            for point in existing_timeline
            if int(point.get("captured_at_ms") or 0) < day_start_ms
        ]
        previous_point = max(
            previous_points,
            key=lambda point: int(point.get("captured_at_ms") or 0),
            default=None,
        )
        day_open_total = _as_float((previous_point or {}).get("total_value"))
    if day_open_total is None:
        day_open_total = _as_float(summary.get("total_value"))

    current_total = _as_float(summary.get("total_value"))
    if current_total is not None and day_open_total is not None:
        day_change = current_total - day_open_total
        summary["total_value_day_change"] = day_change
        summary["total_value_day_change_pct"] = (
            day_change / day_open_total * 100.0 if day_open_total > 0 else None
        )

    prices_complete = all(holding.get("market_value") is not None for holding in holdings)
    if prices_complete:
        upsert_portfolio_daily_snapshot(
            {
                "snapshot_date": snapshot_date,
                "captured_at_ms": captured_at_ms,
                "total_value": summary["total_value"],
                "day_open_total_value": day_open_total,
                "invested_capital": summary["invested_capital"],
                "unrealized_pnl": summary["unrealized_pnl"],
                "strategy_vs_hodl": summary["strategy_vs_hodl"],
                "strategy_vs_hodl_excludes_manual": True,
                "dry_powder": summary["dry_powder"],
                "holdings": [
                    {
                        "asset_symbol": holding["asset_symbol"],
                        "market_value": holding["market_value"],
                        "market_price": holding.get("market_price"),
                        "quantity": holding.get("quantity"),
                        "allocation_pct": holding["allocation_pct"],
                    }
                    for holding in holdings
                ],
            },
            account_key=DEFAULT_ACCOUNT_KEY,
        )
    elif holdings:
        warnings.append("Treasury Timeline was not updated because one or more assets are awaiting a market price.")
    timeline = list_portfolio_daily_snapshots(account_key=DEFAULT_ACCOUNT_KEY, limit=PORTFOLIO_TIMELINE_DAYS)
    historical_edges = _historical_hodl_edges(timeline, transactions)
    financial_timeline = [
        {
            **point,
            "total_gain": point["unrealized_pnl"],
            "strategy_vs_hodl": (
                _as_float(point.get("strategy_vs_hodl"))
                if point.get("strategy_vs_hodl_excludes_manual") is True
                else historical_edges.get(point["snapshot_date"])
            ),
            "vault_reserve": point["dry_powder"],
        }
        for point in timeline
    ]
    return _attach_bargain_timeline_counts(
        financial_timeline,
        swings,
        now_ms=captured_at_ms,
    )


def _portfolio_ledger_and_fuel() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with runtime_db_transaction() as db:
        transactions = list_portfolio_transactions(
            account_key=DEFAULT_ACCOUNT_KEY, newest_first=False, include_record_timestamps=True, path=db,
        )
        return transactions, project_fuel(db, account_key=DEFAULT_ACCOUNT_KEY)


def load_portfolio_snapshot(*, transaction_offset: int = 0) -> tuple[dict[str, Any], list[str]]:
    normalized_offset = max(0, int(transaction_offset))
    transactions, fee_fuel = _portfolio_ledger_and_fuel()
    if backfill_spot_quote_legs(transactions):
        transactions, fee_fuel = _portfolio_ledger_and_fuel()
    holdings, warnings = _derive_holdings(transactions)
    try:
        entry_policy = spot_entries()
    except ValueError:
        # Invalid policy blocks new commitments, not buyback or manual accounting.
        entry_policy = None
        warnings.append("I couldn't verify the Treasury instructions. New automatic entries are blocked.")
    _attach_asset_policies(holdings)
    exchange = _load_spot_exchange_state()
    _attach_exchange_state(holdings, exchange)
    _attach_spot_signal_changes(holdings)
    recovery = spot_inventory_recovery(DEFAULT_ACCOUNT_KEY)
    for holding in holdings:
        holding["recovery"] = recovery.get((holding["asset_symbol"],holding["quote_symbol"]))
    swings = list_spot_swings(
        account_key=DEFAULT_ACCOUNT_KEY,
        materialized_only=True,
    )
    economics_by_swing = _swing_economics_by_id(swings, holdings)
    owner_positions = _derive_owner_positions(transactions)
    accumulations = list_spot_accumulation_target_ratchets(account_key=DEFAULT_ACCOUNT_KEY)
    target_costs = replay_treasury_target_costs(
        [row for row in transactions if row["asset_symbol"] not in STABLE_ASSETS],
        swings,
        economics_by_swing,
        accumulations,
        load_portfolio_target_history(account_key=DEFAULT_ACCOUNT_KEY),
    )
    for holding in holdings:
        target_quantity = holding.get("target_quantity")
        effective_cost = target_costs.get((holding["asset_symbol"], holding["quote_symbol"]))
        holding["effective_entry_cost"] = effective_cost if target_quantity else None
        holding["effective_cost_basis"] = effective_cost * target_quantity if effective_cost is not None and target_quantity else None
    realized_bargain_cash_gain = _attach_asset_performance(
        holdings,
        owner_positions=owner_positions,
        swings=swings,
        economics_by_swing=economics_by_swing,
        accumulations=accumulations,
    )
    open_swings = [
        swing
        for swing in swings
        if economics_by_swing[str(swing["swing_id"])]["status"] != "closed"
    ]
    closed_swings = [
        swing
        for swing in swings
        if economics_by_swing[str(swing["swing_id"])]["status"] == "closed"
    ]
    summary = _summary_from_holdings(
        holdings,
        invested_capital=_derive_invested_capital(transactions),
        realized_bargain_cash_gain=realized_bargain_cash_gain,
        open_swings=open_swings,
        economics_by_swing=economics_by_swing,
        fee_fuel=fee_fuel,
    )
    summary["spot_fee_fuel"] = fee_fuel
    summary["daily_market"] = next((h["intelligence"]["daily_market"] for h in holdings
                                    if (h.get("intelligence") or {}).get("daily_market")), None)
    phases = {}
    for swing in open_swings:
        phase = (swing.get("reference_state") or {}).get("buyback", {}).get("phase", "Pending")
        part = phases.setdefault(phase, dict(count=0, committed=0.))
        part["count"] += 1
        part["committed"] += calculate_sell_origin_committed_quote(swing, economics_by_swing[swing["swing_id"]])
    summary["phases"] = phases
    summary["recovery_pct"] = portfolio_recovery_pct(
        (h.get("target_quantity"), (h.get("recovery") or {}).get("gap", 0.), h.get("market_price"))
        for h in holdings
    )
    if fee_fuel["book_value_quote"] > 0 and summary["total_value"] > 0:
        for holding in holdings:
            if holding["market_value"] is not None:
                holding["allocation_pct"] = holding["market_value"] / summary["total_value"] * 100
    summary["holdings_pnl"] = _manual_target_market_gain(owner_positions, holdings)
    summary["open_swing_count"] = len(open_swings)
    summary["closed_swing_count"] = len(closed_swings)
    summary["total_swing_count"] = len(swings)
    now_ms = int(time.time() * 1000)
    summary.update(
        _bargain_count_day_changes(
            swings,
            economics_by_swing,
            now_ms=now_ms,
        )
    )
    summary["open_swing_asset_count"] = len(
        {(swing["asset_symbol"], swing["quote_symbol"]) for swing in open_swings}
    )
    summary["binance_spot_usdt_free"] = exchange["usdt_free"]
    summary["binance_spot_usdt_locked"] = exchange["usdt_locked"]
    timeline = _portfolio_timeline(summary, holdings, swings, warnings, transactions)
    newest_transactions = list_portfolio_transactions(
        limit=PORTFOLIO_TRANSACTION_PAGE_SIZE,
        offset=normalized_offset,
        newest_first=True,
        account_key=DEFAULT_ACCOUNT_KEY,
    )
    return (
        {
            "path": str(runtime_db_path()),
            "summary": summary,
            "exchange": exchange,
            "spot_entries": entry_policy,
            "holdings": holdings,
            "timeline": timeline,
            "bargain_flow": _bargain_flow(swings, now_ms=now_ms),
            "transactions": newest_transactions,
            "transaction_count": count_portfolio_transactions(account_key=DEFAULT_ACCOUNT_KEY),
            "transaction_limit": PORTFOLIO_TRANSACTION_PAGE_SIZE,
            "transaction_offset": normalized_offset,
        },
        warnings,
    )


def load_portfolio_asset_transactions(
    asset_symbol: str,
    *,
    quote_symbol: str = DEFAULT_QUOTE,
    transaction_offset: int = 0,
) -> dict[str, Any]:
    normalized_asset = _clean_symbol(asset_symbol)
    normalized_quote = _clean_symbol(quote_symbol, default=DEFAULT_QUOTE) or DEFAULT_QUOTE
    normalized_offset = max(0, int(transaction_offset))
    if not normalized_asset:
        raise ValueError("Asset symbol is required.")
    transactions = list_portfolio_transactions(
        limit=PORTFOLIO_TRANSACTION_PAGE_SIZE,
        offset=normalized_offset,
        newest_first=True,
        account_key=DEFAULT_ACCOUNT_KEY,
        asset_symbol=normalized_asset,
        quote_symbol=normalized_quote,
    )
    return {
        "asset_symbol": normalized_asset,
        "quote_symbol": normalized_quote,
        "transactions": transactions,
        "transaction_count": count_portfolio_transactions(
            account_key=DEFAULT_ACCOUNT_KEY,
            asset_symbol=normalized_asset,
            quote_symbol=normalized_quote,
        ),
        "transaction_limit": PORTFOLIO_TRANSACTION_PAGE_SIZE,
        "transaction_offset": normalized_offset,
    }


def _project_swing_ledger_entry(
    swing: dict[str, Any],
    *,
    executions: list[dict[str, Any]] | None = None,
    current_market_price: float | None,
    market_price_updated_at: str | None,
    close_profit_pct: float,
    now_ms: int | None = None,
) -> dict[str, Any]:
    if executions is None:
        executions = list_spot_swing_executions(str(swing["swing_id"]))
    economics = calculate_swing_economics(
        swing,
        executions,
        current_price=current_market_price,
    )
    opened_at_ms = int(swing["opened_at_ms"])
    effective_now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    derived_status = str(economics["status"])
    opening_message = None
    if economics["opening_quantity"] > 0 and economics["weighted_opening_price"] is not None:
        opening_message = spot_order_presentation_message(
            {
                "tx_type": swing["origin_side"],
                "asset_symbol": swing["asset_symbol"],
                "quantity": economics["opening_quantity"],
                "price": economics["weighted_opening_price"],
                "source": swing["source"],
                "reason": swing.get("strategy_reason") or {},
            }
        )
    take_profit_price = None
    reference = swing.get("reference_state") or {}
    close_profit_pct = reference.get("initial_goal", close_profit_pct)
    if derived_status != "closed" and economics["weighted_opening_price"] is not None:
        opening_price = float(economics["weighted_opening_price"])
        profit_fraction = float(close_profit_pct) / 100.0
        take_profit_price = opening_price * (
            1.0 - profit_fraction
            if swing["origin_side"] == "sell"
            else 1.0 + profit_fraction
        )
    buyback = reference.get("buyback")
    if buyback and derived_status != "closed":
        take_profit_price = buyback["trigger"]
        close_profit_pct = buyback["goal"]
    return {
        "entry_type": "swing",
        "entry_id": f"swing:{swing['swing_id']}",
        "occurred_at_ms": opened_at_ms,
        "occurred_at": datetime.fromtimestamp(
            opened_at_ms / 1000,
            tz=timezone.utc,
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "swing": {
            **swing,
            "status": derived_status,
            "current_market_price": current_market_price,
            "market_price_updated_at": market_price_updated_at,
            "take_profit_price": take_profit_price,
            "buyback": buyback,
            "committed": calculate_sell_origin_committed_quote(swing, economics),
            "take_profit_pct": close_profit_pct if take_profit_price is not None else None,
            "opening_message": opening_message,
            "age_seconds": max(
                0,
                int(((swing.get("closed_at_ms") or effective_now_ms) - opened_at_ms) / 1000),
            ),
            "economics": economics,
            "executions": executions,
        },
    }


def load_portfolio_asset_ledger(
    asset_symbol: str,
    *,
    quote_symbol: str = DEFAULT_QUOTE,
    entry_filter: str = "all",
    entry_offset: int = 0,
    sort_by: str = "date",
    sort_direction: str = "desc",
) -> dict[str, Any]:
    normalized_asset = _clean_symbol(asset_symbol)
    normalized_quote = _clean_symbol(quote_symbol, default=DEFAULT_QUOTE) or DEFAULT_QUOTE
    normalized_filter = str(entry_filter or "all").strip().lower()
    normalized_offset = max(0, int(entry_offset))
    normalized_sort = str(sort_by or "date").strip().lower()
    normalized_direction = str(sort_direction or "desc").strip().lower()
    if not normalized_asset:
        raise ValueError("Asset symbol is required.")
    if normalized_filter not in ASSET_LEDGER_FILTERS:
        raise ValueError("Asset Ledger filter must be all, open, or closed.")
    if normalized_sort not in BARGAIN_LEDGER_SORTS:
        raise ValueError("Asset Ledger sort must be date or pnl.")
    if normalized_direction not in BARGAIN_LEDGER_DIRECTIONS:
        raise ValueError("Asset Ledger direction must be asc or desc.")

    def sort_key(item: dict[str, Any]) -> tuple[float, int, str]:
        occurred_at_ms = int(item["occurred_at_ms"])
        if normalized_sort == "pnl":
            if item["entry_type"] == "swing":
                economics = item["swing"]["economics"]
                pnl = (
                    economics["realized_pnl_quote"]
                    if economics["status"] == "closed"
                    else economics["unrealized_pnl_quote"]
                )
            elif item["entry_type"] == "cash":
                pnl = item["cash_event"]["amount_quote"]
            else:
                pnl = item.get("free_cash_delta")
            return float(pnl or 0.0), occurred_at_ms, str(item["entry_id"])
        return float(occurred_at_ms), occurred_at_ms, str(item["entry_id"])

    entries: list[dict[str, Any]] = []
    if normalized_asset in STABLE_ASSETS:
        transactions = list_portfolio_transactions(
            newest_first=False,
            account_key=DEFAULT_ACCOUNT_KEY,
        )
        swings = list_spot_swings(
            account_key=DEFAULT_ACCOUNT_KEY,
            materialized_only=True,
        )
        executions_by_swing = list_spot_swing_executions_bulk(
            [str(swing["swing_id"]) for swing in swings]
        )
        swing_by_id = {str(swing["swing_id"]): swing for swing in swings}
        for transaction in transactions:
            if _clean_symbol(transaction.get("asset_symbol")) != normalized_asset:
                continue
            if str(transaction.get("tx_type") or "").lower() == "custody_transfer":
                continue
            is_quote_leg = bool(transaction.get("spot_quote_leg"))
            swing_id = str(transaction.get("swing_id") or "").strip()
            swing = swing_by_id.get(swing_id)
            if is_quote_leg and swing is not None and swing.get("origin_side") == "sell":
                continue
            tx_type = str(transaction.get("tx_type") or "").lower()
            quantity = _as_float(transaction.get("quantity")) or 0.0
            free_cash_delta = quantity if tx_type in {"buy", "deposit", "adjustment"} else -quantity
            entries.append(
                {
                    "entry_type": "transaction",
                    "entry_id": f"transaction:{transaction['transaction_id']}",
                    "occurred_at_ms": int(transaction["executed_at_ms"]),
                    "occurred_at": transaction["executed_at"],
                    "free_cash_delta": free_cash_delta,
                    "transaction": transaction,
                }
            )

        for swing in swings:
            if swing.get("origin_side") != "sell":
                continue
            executions = executions_by_swing[str(swing["swing_id"])]
            economics = calculate_swing_economics(swing, executions)
            if economics.get("status") != "closed":
                continue
            cash_delta = _as_float(economics.get("realized_cash_gain_quote"))
            if cash_delta is None:
                continue
            occurred_at_ms = int(
                swing.get("closed_at_ms")
                or max((item.get("executed_at_ms") or 0 for item in executions), default=swing["opened_at_ms"])
            )
            entries.append(
                {
                    "entry_type": "cash",
                    "entry_id": f"cash:swing:{swing['swing_id']}",
                    "occurred_at_ms": occurred_at_ms,
                    "occurred_at": datetime.fromtimestamp(
                        occurred_at_ms / 1000,
                        tz=timezone.utc,
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "cash_event": {
                        "event_type": "bargain_settlement",
                        "amount_quote": cash_delta,
                        "asset_symbol": str(swing["asset_symbol"]),
                        "quote_symbol": str(swing["quote_symbol"]),
                        "swing_id": str(swing["swing_id"]),
                        "label": "Bargain settled",
                    },
                }
            )

        entries.sort(key=sort_key, reverse=normalized_direction == "desc")
        paged_entries = entries[normalized_offset:normalized_offset + ASSET_LEDGER_PAGE_SIZE]
        return {
            "asset_symbol": normalized_asset,
            "quote_symbol": normalized_quote,
            "filter": "all",
            "sort": normalized_sort,
            "direction": normalized_direction,
            "entries": paged_entries,
            "entry_count": len(entries),
            "entry_limit": ASSET_LEDGER_PAGE_SIZE,
            "entry_offset": normalized_offset,
        }

    if normalized_filter == "all":
        transactions = list_portfolio_transactions(
            newest_first=False,
            account_key=DEFAULT_ACCOUNT_KEY,
            asset_symbol=normalized_asset,
            quote_symbol=normalized_quote,
        )
        entries.extend(
            {
                "entry_type": "transaction",
                "entry_id": f"transaction:{transaction['transaction_id']}",
                "occurred_at_ms": int(transaction["executed_at_ms"]),
                "occurred_at": transaction["executed_at"],
                "transaction": transaction,
            }
            for transaction in transactions
            if not transaction.get("swing_id") and not transaction.get("spot_quote_leg")
        )

    market_price, _, market_price_updated_at = _fetch_market_price(normalized_asset, normalized_quote)
    close_profit_pct = load_treasury_strategy_config().progression.close_profit_pct
    swings = list_spot_swings(
        account_key=DEFAULT_ACCOUNT_KEY,
        asset_symbol=normalized_asset,
        quote_symbol=normalized_quote,
        materialized_only=True,
    )
    executions_by_swing = list_spot_swing_executions_bulk(
        [str(swing["swing_id"]) for swing in swings]
    )
    for swing in swings:
        entry = _project_swing_ledger_entry(
            swing,
            executions=executions_by_swing[str(swing["swing_id"])],
            current_market_price=market_price,
            market_price_updated_at=market_price_updated_at,
            close_profit_pct=close_profit_pct,
        )
        derived_status = str(entry["swing"]["economics"]["status"])
        if normalized_filter == "open" and derived_status == "closed":
            continue
        if normalized_filter == "closed" and derived_status != "closed":
            continue
        entries.append(entry)

    entries.sort(key=sort_key, reverse=normalized_direction == "desc")
    paged_entries = entries[normalized_offset:normalized_offset + ASSET_LEDGER_PAGE_SIZE]
    return {
        "asset_symbol": normalized_asset,
        "quote_symbol": normalized_quote,
        "filter": normalized_filter,
        "sort": normalized_sort,
        "direction": normalized_direction,
        "entries": paged_entries,
        "entry_count": len(entries),
        "entry_limit": ASSET_LEDGER_PAGE_SIZE,
        "entry_offset": normalized_offset,
    }


def _spot_closes(symbol, start, end):
    # One bounded request. Exclude any candle closing after the last execution.
    intervals = [(1, "1m"), (3, "3m"), (5, "5m"), (15, "15m"), (30, "30m"),
                 (60, "1h"), (120, "2h"), (240, "4h"), (480, "8h"),
                 (720, "12h"), (1440, "1d"), (4320, "3d"), (10080, "1w")]
    interval = next(label for minutes, label in intervals if end-start <= 998 * minutes * 60000)
    query = urllib.parse.urlencode(dict(symbol=symbol, interval=interval, startTime=start,
                                        endTime=end, limit=1000))
    with urllib.request.urlopen("https://api.binance.com/api/v3/klines?" + query, timeout=4) as response:
        rows = json.load(response)
    closes = []
    for row in rows:
        at, price = int(row[6]), float(row[4])
        if start <= at <= end and math.isfinite(price) and price > 0:
            ohl = [float(row[i]) for i in (1,2,3)]
            if all(math.isfinite(v) and v > 0 for v in ohl):
                closes.append(dict(at=at, price=price, open=ohl[0], high=ohl[1], low=ohl[2]))
    return dict(interval=interval, closes=closes)


def spot_bargain_map(swing_id, *, history=False):
    swing = load_spot_swing(swing_id)
    if not swing or swing["account_key"] != DEFAULT_ACCOUNT_KEY:
        return None
    events = [dict(label=e["side"].upper(), at=e["executed_at_ms"], price=e["price"])
              for e in list_spot_swing_executions(swing_id)]
    if not events:
        return None
    state = swing["reference_state"].get("buyback") or {}
    if state.get("armed_at"):
        events.extend([dict(label="Armed",at=state["armed_at"],price=state["arm_price"]),
                       dict(label="Peak",at=state["peak_at"],price=state["peak"])])
    active = swing["status"] != "closed"
    if active and state.get("phase") in ("Adaptive","Armed"):
        events.append(dict(label="Last close",at=state["as_of"],price=state["observed"]))
    result = dict(symbol=swing["asset_symbol"]+swing["quote_symbol"],
                events=sorted(events,key=lambda e:e["at"]), active=active,
                phase=state.get("phase"), trigger=state.get("trigger") if active else None,
                trigger_label="Arm at" if (state.get("goal") or 0)<0 else "Buyback at")
    if history:
        start = result["events"][0]["at"]
        end = int(time.time()*1000) if active else max(e["at"] for e in events if e["label"] in ("SELL", "BUY"))
        result.update(start=start, end=end, initial=state.get("initial", swing["reference_state"].get("initial_goal")),
                      goal=state.get("goal"),
                      adaptive_at=state.get("adaptive_at"), arm_goal=state.get("arm_goal"),
                      goals=state.get("goal_history", []))
        try:
            result.update(_spot_closes(result["symbol"], start, end))
        except (OSError, ValueError, TypeError, IndexError, KeyError, StopIteration):
            result.update(closes=[], history_unavailable=True)
    return result


def load_portfolio_bargain_ledger(
    *,
    phase: str = "All",
    search: str = "",
    entry_filter: str = "all",
    entry_offset: int = 0,
    sort_by: str = "date",
    sort_direction: str = "desc",
) -> dict[str, Any]:
    normalized_filter = str(entry_filter or "all").strip().lower()
    normalized_offset = max(0, int(entry_offset))
    normalized_sort = str(sort_by or "date").strip().lower()
    normalized_direction = str(sort_direction or "desc").strip().lower()
    if normalized_filter not in ASSET_LEDGER_FILTERS:
        raise ValueError("Bargains Ledger filter must be all, open, or closed.")
    if normalized_sort not in {*BARGAIN_LEDGER_SORTS,"age","goal","armed","distance","committed"}:
        raise ValueError("Unknown Bargains Ledger sort.")
    if normalized_direction not in BARGAIN_LEDGER_DIRECTIONS:
        raise ValueError("Bargains Ledger direction must be asc or desc.")

    entries: list[dict[str, Any]] = []
    open_count = 0
    closed_count = 0
    close_profit_pct = load_treasury_strategy_config().progression.close_profit_pct
    swings = list_spot_swings(
        account_key=DEFAULT_ACCOUNT_KEY,
        materialized_only=True,
    )
    price_results = _fetch_market_prices(
        [(str(swing["asset_symbol"]), str(swing["quote_symbol"])) for swing in swings]
    )
    prices = {
        pair: (result[0], result[2])
        for pair, result in price_results.items()
    }
    executions_by_swing = list_spot_swing_executions_bulk(
        [str(swing["swing_id"]) for swing in swings]
    )
    for swing in swings:
        asset_symbol = str(swing["asset_symbol"])
        quote_symbol = str(swing["quote_symbol"])
        pair = (asset_symbol, quote_symbol)
        market_price, market_price_updated_at = prices[pair]
        entry = _project_swing_ledger_entry(
            swing,
            executions=executions_by_swing[str(swing["swing_id"])],
            current_market_price=market_price,
            market_price_updated_at=market_price_updated_at,
            close_profit_pct=close_profit_pct,
        )
        derived_status = str(entry["swing"]["economics"]["status"])
        if derived_status == "closed":
            closed_count += 1
        else:
            open_count += 1
        if search and search.strip().lstrip("#").casefold() not in f"{asset_symbol} {swing['swing_id']}".casefold():
            continue
        if phase != "All" and (entry["swing"]["buyback"] or {}).get("phase") != phase:
            continue
        if normalized_filter == "open" and derived_status == "closed":
            continue
        if normalized_filter == "closed" and derived_status != "closed":
            continue
        entries.append(entry)

    def sort_key(item: dict[str, Any]) -> tuple[float, int, str]:
        s = item["swing"]
        b = s["buyback"] or {}
        trigger = b.get("trigger")
        price = s["current_market_price"]
        metrics = dict(age=s["age_seconds"], committed=s["committed"], goal=b.get("goal"),
                       armed=b["as_of"]-b["armed_at"] if b.get("armed_at") else None,
                       distance=100*(price/trigger-1) if price and trigger else None)
        if normalized_sort in metrics:
            value = metrics[normalized_sort]
            if value is None:
                value = -math.inf if normalized_direction == "desc" else math.inf
            return value, item["occurred_at_ms"], item["entry_id"]
        if normalized_sort == "pnl":
            economics = item["swing"]["economics"]
            pnl = (
                economics["realized_pnl_quote"]
                if economics["status"] == "closed"
                else economics["unrealized_pnl_quote"]
            )
            return float(pnl or 0.0), int(item["occurred_at_ms"]), str(item["entry_id"])
        occurred_at_ms = int(item["occurred_at_ms"])
        return float(occurred_at_ms), occurred_at_ms, str(item["entry_id"])

    entries.sort(key=sort_key, reverse=normalized_direction == "desc")
    paged_entries = entries[normalized_offset:normalized_offset + ASSET_LEDGER_PAGE_SIZE]
    return {
        "filter": normalized_filter,
        "sort": normalized_sort,
        "direction": normalized_direction,
        "entries": paged_entries,
        "entry_count": len(entries),
        "entry_limit": ASSET_LEDGER_PAGE_SIZE,
        "entry_offset": normalized_offset,
        "open_count": open_count,
        "closed_count": closed_count,
        "total_count": open_count + closed_count,
    }


def _with_preview_deadline(intent: dict[str, Any]) -> dict[str, Any]:
    intent["preview_expires_at_ms"] = int(intent["created_at_ms"] + SPOT_ORDER_PREVIEW_TTL_SECONDS * 1000)
    return intent


def _create_spot_order_intent_preview(
    payload: dict[str, Any],
    *,
    source: str,
    swing_id: str | None = None,
    reason_text: str | None = None,
    reason: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not _spot_execution_enabled():
        raise ValueError("Real Spot execution is disabled by the safety switch.")
    normalized_source = str(source or "").strip().lower()
    if normalized_source not in {"manual", "strategy"}:
        raise ValueError("Spot order source must be manual or strategy.")
    asset_symbol = _clean_symbol(payload.get("asset_symbol"))
    quote_symbol = _clean_symbol(payload.get("quote_symbol"), default=DEFAULT_QUOTE) or DEFAULT_QUOTE
    side = str(payload.get("side") or "").strip().lower()
    requested_quantity = _as_float(payload.get("quantity"))
    treasury_intake = bool(payload.get("treasury_intake"))
    use_protected_cash = bool(payload.get("use_protected_cash"))
    if not asset_symbol or asset_symbol in STABLE_ASSETS:
        raise ValueError("Choose a managed Treasury asset for Spot execution.")
    if quote_symbol != DEFAULT_QUOTE:
        raise ValueError("Manual Spot execution currently supports the shared USDT pool only.")
    if side not in {"buy", "sell"}:
        raise ValueError("Spot order side must be buy or sell.")
    if requested_quantity is None or requested_quantity <= 0:
        raise ValueError("Spot order quantity must be greater than zero.")
    if treasury_intake and (normalized_source != "manual" or side != "buy"):
        raise ValueError("Treasury intake is available only for manual Binance Spot buys.")
    if use_protected_cash and (normalized_source != "manual" or side != "buy"):
        raise ValueError("Protected Cash may be authorized only for a manual Spot buy.")

    normalized_swing_id = str(swing_id or "").strip() or None
    normalized_reason_text = str(reason_text or "").strip() or None
    normalized_reason = reason if isinstance(reason, dict) else {}
    strategy_action_type = str(
        payload.get("strategy_action_type") or normalized_reason.get("action_type") or ""
    ).strip().lower()
    standalone_accumulation = (
        normalized_source == "strategy"
        and normalized_swing_id is None
        and strategy_action_type == "accumulate_asset"
        and side == "buy"
    )
    standalone_manual_order = normalized_source == "manual" and normalized_swing_id is None
    if normalized_source == "strategy" and normalized_swing_id is None and not standalone_accumulation:
        raise ValueError("A standalone Strategy Spot order must be Treasury accumulation.")
    if normalized_source == "strategy":
        if not normalized_reason_text and not normalized_reason:
            raise ValueError("Strategy Spot orders require an explainable reason.")
    if normalized_swing_id is not None:
        swing = load_spot_swing(normalized_swing_id)
        if swing is None:
            raise LookupError("The linked Spot Swing was not found.")
        if swing["status"] == "closed":
            raise ValueError("A closed Spot Swing cannot accept another linked order.")
        if swing["account_key"] != DEFAULT_ACCOUNT_KEY:
            raise ValueError("The linked Spot Swing belongs to another Treasury account.")
        if swing["asset_symbol"] != asset_symbol or swing["quote_symbol"] != quote_symbol:
            raise ValueError("The linked Spot Swing market does not match the order intent.")

    snapshot, _ = load_portfolio_snapshot()
    exchange = snapshot["exchange"]
    if not exchange.get("is_balance_verified"):
        raise ValueError("A fresh Binance Spot balance snapshot is required before previewing a real order.")
    if exchange.get("can_trade") is not True:
        raise ValueError("Binance reports that Spot trading is unavailable for this account.")
    holding = next(
        (
            item
            for item in snapshot["holdings"]
            if item["asset_symbol"] == asset_symbol and item["quote_symbol"] == quote_symbol
        ),
        None,
    )
    if treasury_intake and holding is not None:
        raise ValueError(
            f"{asset_symbol} is already under Scrooge's care. Use Trade in its Binance custody card instead."
        )
    if holding is None and not treasury_intake:
        raise LookupError("Treasury asset was not found.")
    if standalone_accumulation and holding.get("trading_objective") != "accumulate_asset":
        raise ValueError("Treasury accumulation requires the ACCUMULATE_ASSET objective.")
    estimated_price = _as_float(holding.get("market_price")) if holding is not None else None
    if estimated_price is None and treasury_intake:
        estimated_price, _, _ = _fetch_market_price(asset_symbol, quote_symbol)
    if estimated_price is None or estimated_price <= 0:
        raise ValueError("A current market price is required before previewing a real order.")

    estimated_quote_value = requested_quantity * estimated_price
    estimated_fee_rate = load_treasury_strategy_config().progression.estimated_fee_rate
    estimated_required_quote = estimated_quote_value * (1.0 + estimated_fee_rate)
    available_quote = _as_float(exchange.get("usdt_free")) or 0.0
    protected_cash_required = 0.0
    projected_gap = None
    if side == "buy":
        swing_executions = (
            list_spot_swing_executions(normalized_swing_id)
            if normalized_swing_id is not None
            else []
        )
        free_reserve = _as_float(
            snapshot["summary"].get(
                "vault_reserve_spendable",
                snapshot["summary"].get("vault_reserve_available"),
            )
        ) or 0.0
        committed_quote = 0.0
        if normalized_swing_id is not None and swing_executions:
            economics = calculate_swing_economics(swing, swing_executions)
            committed_quote = calculate_sell_origin_committed_quote(swing, economics)
            if normalized_source == "manual" and swing["origin_side"]=="sell" and holding:
                gap = (holding.get("recovery") or {}).get("gap",0.)
                projected_gap = max(0.,gap + economics["remaining_quantity"] - requested_quantity)
        retained_quote = _as_float(snapshot["summary"].get("vault_reserve_retained")) or 0.0
        if normalized_source == "manual":
            committed_pool = _as_float(snapshot["summary"].get("vault_reserve_committed")) or 0.0
            exchange_spendable = max(0.0, available_quote - retained_quote - committed_pool)
            free_reserve = exchange_spendable
        committed_only_close = (
            normalized_source == "strategy"
            and normalized_swing_id is not None
            and swing.get("origin_side") == "sell"
        )
        nonprotected_budget = committed_quote + (
            0.0 if committed_only_close else free_reserve
        )
        protected_cash_required = max(0.0, estimated_required_quote - nonprotected_budget)
        managed_quote = nonprotected_budget + (retained_quote if use_protected_cash else 0.0)
        available_quote = min(available_quote, managed_quote)
    if holding is None:
        available_asset = protected_floor = policy_sellable = immediate_sellable = current_quantity = 0.0
    else:
        available_asset = _as_float(holding.get("exchange_binance_free_quantity")) or 0.0
        protected_floor = _as_float(holding.get("protected_floor_quantity")) or 0.0
        policy_sellable = _as_float(holding.get("policy_sellable_quantity")) or 0.0
        immediate_sellable = _as_float(holding.get("immediately_sellable_quantity")) or 0.0
        current_quantity = _as_float(holding.get("quantity")) or 0.0
    projected_holding = current_quantity + requested_quantity if side == "buy" else current_quantity - requested_quantity
    current_target = _as_float(holding.get("target_quantity")) if holding is not None else None
    projected_target = None
    if standalone_manual_order and not treasury_intake and current_target is not None:
        target_delta = requested_quantity if side == "buy" else -requested_quantity
        projected_target = max(0.0, current_target + target_delta)

    if side == "buy" and estimated_required_quote > available_quote + 0.00000001:
        protected_hint = (
            " Authorize Protected Cash to cover the remainder."
            if not use_protected_cash
            and protected_cash_required > 0
            and protected_cash_required <= (_as_float(snapshot["summary"].get("vault_reserve_retained")) or 0.0) + 1e-8
            else ""
        )
        raise ValueError(
            f"Estimated order cost is ${estimated_required_quote:,.2f}, but only ${available_quote:,.2f} USDT is available."
            f"{protected_hint}"
        )
    if side == "sell":
        if standalone_manual_order and requested_quantity > available_asset + 0.00000001:
            raise ValueError(
                f"Requested sell exceeds the Binance Free balance of {available_asset:.8f} {asset_symbol}."
            )
        if not standalone_manual_order and requested_quantity > immediate_sellable + 0.00000001:
            raise ValueError(
                f"Requested sell exceeds the immediately sellable inventory of {immediate_sellable:.8f} {asset_symbol}."
            )
        if not standalone_manual_order and projected_holding < protected_floor - 0.00000001:
            raise ValueError(
                f"Requested sell would reduce the holding below the Protected Floor of {protected_floor:.8f} {asset_symbol}."
            )

    intent_id = uuid.uuid4().hex
    intent = create_spot_order_intent(
        {
            "intent_id": intent_id,
            "client_order_id": f"scr{intent_id}",
            "account_key": DEFAULT_ACCOUNT_KEY,
            "venue": "binance",
            "symbol": f"{asset_symbol}{quote_symbol}",
            "asset_symbol": asset_symbol,
            "quote_symbol": quote_symbol,
            "side": side,
            "requested_quantity": requested_quantity,
            "estimated_price": estimated_price,
            "estimated_quote_value": estimated_quote_value,
            "available_quote_quantity": available_quote,
            "available_asset_quantity": available_asset,
            "protected_floor_quantity": protected_floor,
            "policy_sellable_quantity": policy_sellable,
            "projected_holding_quantity": projected_holding,
            "source": normalized_source,
            "swing_id": normalized_swing_id,
            "reason_text": normalized_reason_text,
            "reason": normalized_reason,
            "strategy_action_type": strategy_action_type or None,
            "strategy_action_key": str(payload.get("strategy_action_key") or "").strip() or None,
            "minimum_opening_price_exclusive": _as_float(
                payload.get("minimum_opening_price_exclusive")
            ),
            "maximum_opening_price_exclusive": _as_float(
                payload.get("maximum_opening_price_exclusive")
            ),
            "treasury_intake": treasury_intake,
            "use_protected_cash": use_protected_cash,
            "estimated_protected_cash_required": protected_cash_required,
            "projected_gap":projected_gap,
            "estimated_committed": min(committed_quote, estimated_required_quote) if side=="buy" else 0.,
            "estimated_spendable": max(0.,estimated_required_quote-committed_quote-protected_cash_required) if side=="buy" else 0.,
            "initial_target_quantity": requested_quantity if treasury_intake else None,
            "projected_target_quantity": projected_target,
            "preview_expires_at_ms": int((time.time() + SPOT_ORDER_PREVIEW_TTL_SECONDS) * 1000),
        }
    )
    return _with_preview_deadline(intent)


def create_spot_order_preview(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a user-confirmed manual intent; public payloads cannot impersonate strategy orders."""
    return _create_spot_order_intent_preview(payload, source="manual")


def create_fee_fuel_preview(budget_quote: float) -> dict[str, Any]:
    if not _spot_execution_enabled():
        raise ValueError("Real Spot execution is disabled by the safety switch.")
    budget = parse_budget(budget_quote)
    portfolio, _ = load_portfolio_snapshot()
    if portfolio["summary"]["spot_fee_fuel"]["started_at_ms"] is None:
        raise ValueError("BNB fee accounting has not been initialized by the live bot.")
    exchange = portfolio["exchange"]
    if not exchange.get("is_balance_verified") or exchange.get("can_trade") is not True:
        raise ValueError("A fresh, trade-enabled Binance Spot balance is required.")
    spendable = spendable_for_fuel(portfolio, exchange.get("usdt_free"))
    if budget > spendable:
        raise ValueError(f"Only ${spendable:,.2f} USDT is spendable for BNB fee fuel.")
    price, _, _ = _fetch_market_price("BNB", "USDT")
    if price is None or price <= 0:
        raise ValueError("A current BNB price is required for the preview.")
    intent_id = uuid.uuid4().hex
    intent = create_spot_order_intent({
        "intent_id": intent_id,
        "client_order_id": f"scr{intent_id}",
        "account_key": DEFAULT_ACCOUNT_KEY,
        "source": "manual",
        "symbol": "BNBUSDT",
        "asset_symbol": "BNB",
        "quote_symbol": "USDT",
        "side": "buy",
        "estimated_price": price,
        "requested_quantity": float(budget) / price,
        "estimated_quote_value": float(budget),
        "available_quote_quantity": float(spendable),
        "order_purpose": FUEL_PURPOSE,
        "fee_fuel_budget_quote": str(budget),
    })
    return _with_preview_deadline(intent)


def create_bargain_close_preview(
    swing_id: str,
    *,
    use_protected_cash: bool = False,
) -> dict[str, Any]:
    """Prepare a user-confirmed closing order while preserving Bargain accounting."""
    normalized_swing_id = str(swing_id or "").strip()
    swing = load_spot_swing(normalized_swing_id)
    if swing is None or swing.get("account_key") != DEFAULT_ACCOUNT_KEY:
        raise LookupError("The Bargain was not found.")

    executions = list_spot_swing_executions(normalized_swing_id)
    market_price, _, _ = _fetch_market_price(swing["asset_symbol"], swing["quote_symbol"])
    if market_price is None or market_price <= 0:
        raise ValueError("A current market price is required before closing a Bargain.")
    economics = calculate_swing_economics(swing, executions, current_price=market_price)
    if economics["status"] == "closed":
        raise ValueError("This Bargain is already closed.")

    remaining_quantity = float(economics.get("remaining_quantity") or 0.0)
    if remaining_quantity <= 0:
        raise ValueError("This Bargain has no executed opening quantity to close.")

    quantity = remaining_quantity
    quantity_basis = "remaining_asset"
    if swing["origin_side"] == "sell" and swing.get("trading_objective") == "accumulate_asset":
        estimated_fee_rate = load_treasury_strategy_config().progression.estimated_fee_rate
        opening_quote = float(economics.get("opening_quote_quantity") or 0.0)
        closing_quote = float(economics.get("closing_quote_quantity") or 0.0)
        opening_quote_fee = float(
            (economics.get("fees_by_asset") or {}).get(swing["quote_symbol"], 0.0)
        )
        reusable_quote = max(0.0, opening_quote - opening_quote_fee - closing_quote)
        objective_quantity = reusable_quote / (market_price * (1.0 + estimated_fee_rate))
        quantity = max(remaining_quantity, objective_quantity)
        quantity_basis = "objective_or_remaining_asset"

    reason = {
        "action_type": "close",
        "close_reason": "manual",
        "requested_by": "treasury_control",
        "weighted_opening_price": economics.get("weighted_opening_price"),
        "market_price": market_price,
        "remaining_quantity": remaining_quantity,
        "quantity_basis": quantity_basis,
    }
    return _create_spot_order_intent_preview(
        {
            "asset_symbol": swing["asset_symbol"],
            "quote_symbol": swing["quote_symbol"],
            "side": economics["closing_side"],
            "quantity": quantity,
            "use_protected_cash": use_protected_cash,
        },
        source="manual",
        swing_id=normalized_swing_id,
        reason_text="Manual Bargain close requested from Treasury Control.",
        reason=reason,
    )


def create_strategy_spot_order_intent(payload: dict[str, Any]) -> dict[str, Any]:
    """Prepare a strategy intent without submitting it or bypassing the common executor."""
    return _create_spot_order_intent_preview(
        payload,
        source="strategy",
        swing_id=str(payload.get("swing_id") or "").strip() or None,
        reason_text=str(payload.get("reason_text") or "").strip() or None,
        reason=payload.get("reason") if isinstance(payload.get("reason"), dict) else None,
    )


def get_spot_order_intent(intent_id: str) -> dict[str, Any]:
    intent = load_spot_order_intent(intent_id)
    if intent is None:
        raise LookupError("Spot order preview was not found.")
    _with_preview_deadline(intent)
    intent["is_preview_expired"] = (
        intent["status"] == "previewed"
        and time.time() * 1000 > intent["preview_expires_at_ms"]
    )
    intent["status_history"] = list_spot_order_status_events(intent_id)
    return intent


def create_portfolio_transaction(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    tx_type = str(payload.get("tx_type") or "").strip().lower()
    if tx_type not in TRANSACTION_TYPES:
        raise ValueError("Unsupported portfolio transaction type.")

    asset_symbol = _clean_symbol(payload.get("asset_symbol"))
    if not asset_symbol:
        raise ValueError("Asset symbol is required.")

    quantity = _as_float(payload.get("quantity"))
    if quantity is None or quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    price = _as_float(payload.get("price"))
    if tx_type in {"buy", "sell"} and (price is None or price <= 0):
        raise ValueError("Entry cost is required for buy and sell transactions.")

    quote_symbol = _clean_symbol(payload.get("quote_symbol"), default=DEFAULT_QUOTE) or DEFAULT_QUOTE
    if (
        tx_type == "deposit"
        and asset_symbol not in STABLE_ASSETS
        and (price is None or price <= 0)
    ):
        raise ValueError("Entry cost is required when bringing a non-stable asset into Treasury.")

    custody_location = _clean_custody(payload.get("custody_location"))
    fee_amount = _as_float(payload.get("fee_amount"))
    if fee_amount is not None and fee_amount < 0:
        raise ValueError("Fee cannot be negative.")

    transaction = {
        "transaction_id": str(payload.get("transaction_id") or uuid.uuid4()),
        "account_key": DEFAULT_ACCOUNT_KEY,
        "executed_at": str(payload.get("executed_at") or "").strip() or _now_text(),
        "tx_type": tx_type,
        "asset_symbol": asset_symbol,
        "quote_symbol": quote_symbol,
        "quantity": quantity,
        "price": price,
        "fee_amount": fee_amount,
        "fee_asset": _clean_symbol(payload.get("fee_asset")) or quote_symbol,
        "source": str(payload.get("source") or "manual").strip().lower() or "manual",
        "status": str(payload.get("status") or "settled").strip().lower() or "settled",
        "note": str(payload.get("note") or "").strip() or None,
        "external_order_id": str(payload.get("external_order_id") or "").strip() or None,
        "custody_location": custody_location,
        "source_custody": None,
        "destination_custody": None,
        "capital_effect": str(payload.get("capital_effect") or "").strip().lower() or None,
        "office_transfer_direction": (
            str(payload.get("office_transfer_direction") or "").strip().lower() or None
        ),
    }
    transactions = list_portfolio_transactions(account_key=DEFAULT_ACCOUNT_KEY, newest_first=False)
    _validate_nonnegative_stacks([*transactions, transaction])
    appended = append_portfolio_transaction(transaction)
    project_portfolio_transaction(appended)
    snapshot, warnings = load_portfolio_snapshot()
    return {"transaction": appended, "portfolio": snapshot}, warnings


def record_confirmed_office_transfer(
    *,
    transfer_ref: str,
    direction: str,
    quantity: float,
    external_transfer_id: str | None,
    protected_cash_required: float = 0.0,
) -> tuple[dict[str, Any], list[str]]:
    normalized_ref = str(transfer_ref or "").strip()
    normalized_direction = str(direction or "").strip().lower()
    if not normalized_ref:
        raise ValueError("Office transfer reference is required.")
    if normalized_direction not in {"to_office", "from_office"}:
        raise ValueError("Office transfer direction is invalid.")
    existing_id = f"office-transfer:{normalized_ref}"
    existing = next(
        (
            item
            for item in list_portfolio_transactions(account_key=DEFAULT_ACCOUNT_KEY)
            if item.get("transaction_id") == existing_id
        ),
        None,
    )
    if existing is not None:
        snapshot, warnings = load_portfolio_snapshot()
        return {"transaction": existing, "portfolio": snapshot}, warnings
    is_incoming = normalized_direction == "from_office"
    return create_portfolio_transaction(
        {
            "transaction_id": existing_id,
            "tx_type": "deposit" if is_incoming else "withdraw",
            "asset_symbol": DEFAULT_QUOTE,
            "quote_symbol": DEFAULT_QUOTE,
            "quantity": quantity,
            "price": 1.0,
            "source": "binance_office_transfer",
            "capital_effect": "contribution" if is_incoming else "withdrawal",
            "custody_location": "binance",
            "external_order_id": external_transfer_id,
            "office_transfer_direction": normalized_direction,
            "protected_cash_required": max(0.0, float(protected_cash_required or 0.0)),
            "note": (
                "Transferred USDT from Binance USD-M Futures Office to Treasury."
                if is_incoming
                else "Transferred USDT from Treasury to Binance USD-M Futures Office."
            ),
        }
    )


def create_custody_transfer(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    asset_symbol = _clean_symbol(payload.get("asset_symbol"))
    if not asset_symbol:
        raise ValueError("Asset symbol is required.")
    quantity = _as_float(payload.get("quantity"))
    if quantity is None or quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")
    source_custody = _clean_custody(payload.get("source_custody"))
    destination_custody = _clean_custody(payload.get("destination_custody"))
    if source_custody == destination_custody:
        raise ValueError("Source and destination custody must be different.")
    quote_symbol = _clean_symbol(payload.get("quote_symbol"), default=DEFAULT_QUOTE) or DEFAULT_QUOTE
    transaction = {
        "transaction_id": str(uuid.uuid4()),
        "account_key": DEFAULT_ACCOUNT_KEY,
        "executed_at": str(payload.get("executed_at") or "").strip() or _now_text(),
        "tx_type": "custody_transfer",
        "asset_symbol": asset_symbol,
        "quote_symbol": quote_symbol,
        "quantity": quantity,
        "price": None,
        "fee_amount": None,
        "fee_asset": None,
        "source": "manual",
        "status": "settled",
        "note": str(payload.get("note") or "").strip() or None,
        "external_order_id": None,
        "custody_location": "unassigned",
        "source_custody": source_custody,
        "destination_custody": destination_custody,
    }
    transactions = list_portfolio_transactions(account_key=DEFAULT_ACCOUNT_KEY, newest_first=False)
    _validate_nonnegative_stacks([*transactions, transaction])
    appended = append_portfolio_transaction(transaction)
    project_portfolio_transaction(appended)
    snapshot, warnings = load_portfolio_snapshot()
    return {"transaction": appended, "portfolio": snapshot}, warnings


def update_portfolio_asset_policy(
    asset_symbol: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    normalized_asset = _clean_symbol(asset_symbol)
    quote_symbol = _clean_symbol(payload.get("quote_symbol"), default=DEFAULT_QUOTE) or DEFAULT_QUOTE
    target_quantity = _as_float(payload.get("target_quantity"))
    minimum_holding_pct = _as_float(payload.get("minimum_holding_pct"))
    objective_was_provided = "trading_objective" in payload
    trading_objective = str(payload.get("trading_objective") or "accumulate_cash").strip().lower()
    if not normalized_asset:
        raise ValueError("Asset symbol is required.")
    if normalized_asset in STABLE_ASSETS:
        raise ValueError("Dry Powder does not use an asset holding policy.")
    if target_quantity is None or target_quantity <= 0:
        raise ValueError("Target Holding must be greater than zero.")
    if minimum_holding_pct is None or not 0 <= minimum_holding_pct <= 100:
        raise ValueError("Minimum Holding must be between 0% and 100%.")
    if objective_was_provided and trading_objective not in {"accumulate_cash", "accumulate_asset"}:
        raise ValueError("Trading Objective must be Accumulate Cash or Accumulate Asset.")

    transactions = list_portfolio_transactions(account_key=DEFAULT_ACCOUNT_KEY, newest_first=False)
    holdings, _ = _derive_holdings(transactions)
    if not any(
        holding["asset_symbol"] == normalized_asset and holding["quote_symbol"] == quote_symbol
        for holding in holdings
    ):
        raise LookupError("Treasury asset was not found.")

    policy_payload = {
        "asset_symbol": normalized_asset,
        "quote_symbol": quote_symbol,
        "target_quantity": target_quantity,
        "minimum_holding_pct": minimum_holding_pct,
    }
    if objective_was_provided:
        policy_payload["trading_objective"] = trading_objective
    policy = upsert_portfolio_asset_policy(
        policy_payload,
        account_key=DEFAULT_ACCOUNT_KEY,
    )
    append_treasury_event(
        code="treasury_policy_updated",
        message=(
            f"Updated {normalized_asset} policy: target {_format_quantity(target_quantity)} "
            f"{normalized_asset}, minimum holding {_format_quantity(minimum_holding_pct)}%, "
            f"objective {(policy.get('trading_objective') or 'unset').replace('_', ' ')}."
        ),
        source_ref=f"portfolio_policy_update:{uuid.uuid4()}",
        context=dict(policy),
    )
    snapshot, warnings = load_portfolio_snapshot()
    return {"policy": policy, "portfolio": snapshot}, warnings


def update_portfolio_cash_policy(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    retention_pct = _as_float(payload.get("free_cash_retention_pct"))
    if retention_pct is None or not 0 <= retention_pct <= 100:
        raise ValueError("Free Cash Retention must be between 0% and 100%.")
    policy = upsert_portfolio_cash_policy(
        retention_pct,
        account_key=DEFAULT_ACCOUNT_KEY,
    )
    append_treasury_event(
        code="treasury_cash_policy_updated",
        message=f"Updated Free Cash Retention to {_format_quantity(retention_pct)}%.",
        context=policy,
    )
    snapshot, warnings = load_portfolio_snapshot()
    return {"policy": policy, "portfolio": snapshot}, warnings


def transfer_portfolio_retained_cash(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    direction = str(payload.get("direction") or "").strip().lower()
    if direction not in {"to_retained", "to_spendable"}:
        raise ValueError("Cash transfer direction must be to_retained or to_spendable.")
    quantity = _as_float(payload.get("quantity"))
    if quantity is None or quantity <= 0:
        raise ValueError("Cash transfer must be greater than zero.")
    snapshot, _ = load_portfolio_snapshot()
    retained = _as_float(snapshot["summary"].get("vault_reserve_retained")) or 0.0
    spendable = _as_float(snapshot["summary"].get("vault_reserve_spendable")) or 0.0
    reference_id = f"protected-cash-transfer:{uuid.uuid4().hex}"
    context = {"requested_by": "treasury_control", "direction": direction}
    if direction == "to_retained":
        if quantity > spendable + 1e-8:
            raise ValueError(f"Only ${spendable:,.2f} of Spendable Cash is currently available to retain.")
        adjustment = credit_portfolio_retained_cash(
            quantity,
            reference_id=reference_id,
            credit_type="manual_lock",
            account_key=DEFAULT_ACCOUNT_KEY,
            context=context,
        )
        adjusted_quote = float(adjustment["credited_quote"])
        event_code = "treasury_cash_manually_retained"
        message = f"Moved ${adjusted_quote:,.2f} from Spendable Cash to Protected Cash."
    else:
        if quantity > retained + 1e-8:
            raise ValueError(f"Only ${retained:,.2f} of Protected Cash is currently available to release.")
        adjustment = consume_portfolio_retained_cash(
            quantity,
            reference_id=reference_id,
            use_type="release",
            account_key=DEFAULT_ACCOUNT_KEY,
            context=context,
        )
        adjusted_quote = float(adjustment["consumed_quote"])
        event_code = "treasury_protected_cash_released"
        message = f"Moved ${adjusted_quote:,.2f} from Protected Cash to Spendable Cash."
    append_treasury_event(
        code=event_code,
        tone="neutral",
        message=message,
        source_ref=adjustment["reference_id"],
        context=adjustment,
    )
    refreshed, warnings = load_portfolio_snapshot()
    policy = load_portfolio_cash_policy(account_key=DEFAULT_ACCOUNT_KEY)
    return {"policy": policy, "portfolio": refreshed}, warnings


def release_portfolio_retained_cash(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    return transfer_portfolio_retained_cash({**payload, "direction": "to_spendable"})


def set_portfolio_transaction_status(
    transaction_id: str,
    status: str,
) -> tuple[dict[str, Any], list[str]]:
    normalized_status = str(status or "").strip().lower()
    if normalized_status not in {"settled", "voided"}:
        raise ValueError("Transaction status must be settled or voided.")
    transactions = list_portfolio_transactions(account_key=DEFAULT_ACCOUNT_KEY, newest_first=False)
    transaction_found = False
    proposed_transactions: list[dict[str, Any]] = []
    for transaction in transactions:
        proposed = dict(transaction)
        if proposed.get("transaction_id") == transaction_id:
            proposed["status"] = normalized_status
            transaction_found = True
        proposed_transactions.append(proposed)
    if not transaction_found:
        raise LookupError("Treasury entry was not found.")
    _validate_nonnegative_stacks(proposed_transactions)
    transaction = update_portfolio_transaction_status(transaction_id, normalized_status)
    if transaction is None:
        raise LookupError("Treasury entry was not found.")
    action = "Restored" if normalized_status == "settled" else "Voided"
    append_treasury_event(
        code="treasury_transaction_restored" if normalized_status == "settled" else "treasury_transaction_voided",
        message=(
            f"{action} the {str(transaction.get('tx_type') or 'entry').replace('_', ' ')} entry for "
            f"{_format_quantity(transaction.get('quantity'))} {transaction.get('asset_symbol')}."
        ),
        tone="neutral" if normalized_status == "settled" else "negative",
        source_ref=f"portfolio_transaction_status:{transaction_id}:{normalized_status}:{uuid.uuid4()}",
        context={"transaction_id": transaction_id, "status": normalized_status},
    )
    snapshot, warnings = load_portfolio_snapshot()
    return {"transaction": transaction, "portfolio": snapshot}, warnings
