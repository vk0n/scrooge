"""Exchange filters and quantization rules for Spot execution."""

from __future__ import annotations

from decimal import (
    Decimal,
    InvalidOperation,
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_UP,
)
from typing import Any


class BelowOrderMinimum(ValueError):
    """The available inventory cannot form a minimum-sized order."""


def as_decimal(value: Any) -> Decimal | None:
    try:
        numeric = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return numeric if numeric.is_finite() else None


def format_decimal(value: Decimal) -> str:
    return format(value.normalize(), "f")


def normalize_market_quantity(
    symbol_info: dict[str, Any],
    requested_quantity: float,
) -> tuple[Decimal, Decimal]:
    """Apply the same Binance market lot rules for live and simulated orders."""
    filters = {
        str(item.get("filterType") or ""): item
        for item in symbol_info.get("filters", [])
        if isinstance(item, dict)
    }
    market_lot_filter = filters.get("MARKET_LOT_SIZE")
    market_step = as_decimal(market_lot_filter.get("stepSize")) if isinstance(market_lot_filter, dict) else None
    lot_filter = market_lot_filter if market_step is not None and market_step > 0 else filters.get("LOT_SIZE")
    if not isinstance(lot_filter, dict):
        raise ValueError("Binance did not return a market lot-size rule for this symbol.")
    step_size = as_decimal(lot_filter.get("stepSize"))
    min_quantity = as_decimal(lot_filter.get("minQty")) or Decimal("0")
    max_quantity = as_decimal(lot_filter.get("maxQty")) or Decimal("0")
    requested = as_decimal(requested_quantity)
    if requested is None or requested <= 0:
        raise ValueError("Spot order quantity must be greater than zero.")
    if step_size is None or step_size <= 0:
        normalized = requested
        step_size = Decimal("0")
    else:
        step_count = requested / step_size
        nearest_step_count = step_count.to_integral_value(rounding=ROUND_HALF_UP)
        # Quantities derived from prior float executions can land infinitesimally
        # below an exact exchange step (for example 261.17999999999995).
        if abs(step_count - nearest_step_count) <= Decimal("1e-9"):
            step_count = nearest_step_count
        normalized = step_count.to_integral_value(rounding=ROUND_DOWN) * step_size
    if normalized <= 0:
        raise BelowOrderMinimum("Spot order quantity rounds to zero under the Binance step size.")
    if normalized < min_quantity:
        raise BelowOrderMinimum(f"Quantity is below Binance minimum {format_decimal(min_quantity)}.")
    if max_quantity > 0 and normalized > max_quantity:
        raise ValueError(f"Quantity exceeds Binance maximum {format_decimal(max_quantity)}.")
    return normalized, step_size


def normalize_limit_quantity(
    symbol_info: dict[str, Any],
    requested_quantity: float,
) -> tuple[Decimal, Decimal]:
    """Apply Binance LOT_SIZE rules used by LIMIT orders."""
    filters = {
        str(item.get("filterType") or ""): item
        for item in symbol_info.get("filters", [])
        if isinstance(item, dict)
    }
    lot_filter = filters.get("LOT_SIZE")
    if not isinstance(lot_filter, dict):
        raise ValueError("Binance did not return a lot-size rule for this symbol.")
    step_size = as_decimal(lot_filter.get("stepSize"))
    min_quantity = as_decimal(lot_filter.get("minQty")) or Decimal("0")
    max_quantity = as_decimal(lot_filter.get("maxQty")) or Decimal("0")
    requested = as_decimal(requested_quantity)
    if requested is None or requested <= 0:
        raise ValueError("Spot order quantity must be greater than zero.")
    if step_size is None or step_size <= 0:
        normalized = requested
        step_size = Decimal("0")
    else:
        step_count = requested / step_size
        nearest_step_count = step_count.to_integral_value(rounding=ROUND_HALF_UP)
        if abs(step_count - nearest_step_count) <= Decimal("1e-9"):
            step_count = nearest_step_count
        normalized = step_count.to_integral_value(rounding=ROUND_DOWN) * step_size
    if normalized <= 0:
        raise ValueError("Spot order quantity rounds to zero under the Binance step size.")
    if normalized < min_quantity:
        raise ValueError(f"Quantity is below Binance minimum {format_decimal(min_quantity)}.")
    if max_quantity > 0 and normalized > max_quantity:
        raise ValueError(f"Quantity exceeds Binance maximum {format_decimal(max_quantity)}.")
    return normalized, step_size


def next_sell_limit_price(
    symbol_info: dict[str, Any],
    previous_opening_price: float,
) -> Decimal:
    """Return the first valid Binance price tick strictly above a prior SELL fill."""
    filters = {
        str(item.get("filterType") or ""): item
        for item in symbol_info.get("filters", [])
        if isinstance(item, dict)
    }
    price_filter = filters.get("PRICE_FILTER")
    if not isinstance(price_filter, dict):
        raise ValueError("Binance did not return a price-filter rule for this symbol.")
    tick_size = as_decimal(price_filter.get("tickSize"))
    previous = as_decimal(previous_opening_price)
    min_price = as_decimal(price_filter.get("minPrice")) or Decimal("0")
    max_price = as_decimal(price_filter.get("maxPrice")) or Decimal("0")
    if tick_size is None or tick_size <= 0:
        raise ValueError("Binance did not return a valid price tick for this symbol.")
    if previous is None or previous <= 0:
        raise ValueError("Previous Spot opening price must be greater than zero.")
    next_price = (previous / tick_size).to_integral_value(rounding=ROUND_FLOOR) * tick_size
    next_price += tick_size
    next_price = max(next_price, min_price)
    if max_price > 0 and next_price > max_price:
        raise ValueError("Required Spot opening price exceeds the Binance maximum price.")
    return next_price


def next_buy_limit_price(
    symbol_info: dict[str, Any],
    previous_opening_price: float,
) -> Decimal:
    """Return the highest valid Binance price tick strictly below a prior BUY fill."""
    filters = {
        str(item.get("filterType") or ""): item
        for item in symbol_info.get("filters", [])
        if isinstance(item, dict)
    }
    price_filter = filters.get("PRICE_FILTER")
    if not isinstance(price_filter, dict):
        raise ValueError("Binance did not return a price-filter rule for this symbol.")
    tick_size = as_decimal(price_filter.get("tickSize"))
    previous = as_decimal(previous_opening_price)
    min_price = as_decimal(price_filter.get("minPrice")) or Decimal("0")
    max_price = as_decimal(price_filter.get("maxPrice")) or Decimal("0")
    if tick_size is None or tick_size <= 0:
        raise ValueError("Binance did not return a valid price tick for this symbol.")
    if previous is None or previous <= 0:
        raise ValueError("Previous Spot opening price must be greater than zero.")
    next_price = (previous / tick_size).to_integral_value(rounding=ROUND_CEILING) * tick_size
    next_price -= tick_size
    if next_price < min_price or next_price <= 0:
        raise ValueError("Required Spot opening price is below the Binance minimum price.")
    if max_price > 0 and next_price > max_price:
        raise ValueError("Required Spot opening price exceeds the Binance maximum price.")
    return next_price


def validate_strategy_order_candidate(
    symbol_info: dict[str, Any],
    *,
    requested_quantity: float,
    market_price: float,
    side: str,
    action_type: str,
    minimum_opening_price_exclusive: float | None = None,
    maximum_opening_price_exclusive: float | None = None,
    trading_objective: str = "",
    close_profit_pct: float = 0.0,
    estimated_fee_rate: float = 0.0,
) -> tuple[Decimal, Decimal | None]:
    """Validate deterministic exchange constraints before persisting a strategy order."""
    normalized_side = str(side or "").strip().lower()
    normalized_action = str(action_type or "").strip().lower()
    price = as_decimal(market_price)
    if price is None or price <= 0:
        raise ValueError("Spot candidate requires a positive market price.")

    guarded_sell_opening = (
        normalized_action == "open"
        and normalized_side == "sell"
        and minimum_opening_price_exclusive is not None
        and float(minimum_opening_price_exclusive) > 0
    )
    guarded_accumulation = (
        normalized_action == "accumulate_asset"
        and normalized_side == "buy"
        and maximum_opening_price_exclusive is not None
        and float(maximum_opening_price_exclusive) > 0
    )

    limit_price: Decimal | None = None
    if guarded_sell_opening:
        limit_price = next_sell_limit_price(
            symbol_info,
            float(minimum_opening_price_exclusive),
        )
        if price < limit_price:
            raise ValueError(
                "Strategy SELL level is waiting for a price above the previous campaign opening."
            )
        quantity, _ = normalize_limit_quantity(symbol_info, requested_quantity)
    elif guarded_accumulation:
        limit_price = next_buy_limit_price(
            symbol_info,
            float(maximum_opening_price_exclusive),
        )
        if price > limit_price:
            raise ValueError(
                "Strategy accumulation level is waiting for a price below the previous campaign opening."
            )
        quantity, _ = normalize_limit_quantity(symbol_info, requested_quantity)
    else:
        quantity, _ = normalize_market_quantity(symbol_info, requested_quantity)

    validation_price = limit_price if limit_price is not None else price
    validate_market_notional(
        symbol_info,
        quantity=quantity,
        price=float(validation_price),
    )
    if normalized_action == "open" and normalized_side == "sell":
        validate_sell_opening_round_trip(
            symbol_info,
            quantity=quantity,
            price=float(validation_price),
            trading_objective=trading_objective,
            close_profit_pct=close_profit_pct,
            estimated_fee_rate=estimated_fee_rate,
        )
    return quantity, limit_price


def cleanup_buy_limit(symbol_info, quantity, committed, fee_rate, market_price):
    """Bound a FOK buy by remaining net proceeds, including estimated fees."""
    quantity, _ = normalize_limit_quantity(symbol_info, quantity)
    rule = next((f for f in symbol_info["filters"] if f.get("filterType") == "PRICE_FILTER"), {})
    tick = as_decimal(rule.get("tickSize"))
    if not tick or tick <= 0:
        raise ValueError("Cleanup requires a valid Binance price tick.")
    ceiling = Decimal(str(committed)) / (quantity * (1 + Decimal(str(fee_rate))))
    market = Decimal(str(market_price))
    limit = min(ceiling, market + tick, as_decimal(rule.get("maxPrice")) or ceiling)
    limit = (limit / tick).to_integral_value(rounding=ROUND_FLOOR) * tick
    if limit < market or limit < (as_decimal(rule.get("minPrice")) or 0):
        raise ValueError("Cleanup price exceeds this Bargain's committed budget.")
    validate_market_notional(symbol_info, quantity=quantity, price=limit)
    return quantity, limit


def absorb_sell_dust(symbol_info, requested, sellable, remaining, *, market_price,
                     trading_objective, close_profit_pct, estimated_fee_rate,
                     minimum_opening_price_exclusive=None):
    """After preflight, absorb only physical dust, never promote a subminimum order."""
    def valid(q, guard=None):
        return validate_strategy_order_candidate(
            symbol_info, requested_quantity=q, side="sell", action_type="open",
            market_price=market_price, trading_objective=trading_objective,
            close_profit_pct=close_profit_pct, estimated_fee_rate=estimated_fee_rate,
            minimum_opening_price_exclusive=guard,
        )[0]

    try:
        original = normalize_market_quantity(symbol_info, requested)[0]
        remainder = sellable - float(original)
        if remainder <= 0 or remaining <= float(original):
            return requested, 0.
        try:
            valid(remainder)
        except BelowOrderMinimum:
            valid(requested, minimum_opening_price_exclusive)
            enlarged = valid(min(sellable, remaining))
            if enlarged > original:
                valid(float(enlarged), minimum_opening_price_exclusive)
                return float(enlarged), float(enlarged-original)
    except ValueError:
        pass
    return requested, 0.


def validate_market_notional(
    symbol_info: dict[str, Any],
    *,
    quantity: Decimal,
    price: float,
) -> None:
    filters = {
        str(item.get("filterType") or ""): item
        for item in symbol_info.get("filters", [])
        if isinstance(item, dict)
    }
    notional_filter = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL")
    if not isinstance(notional_filter, dict):
        return
    min_notional = as_decimal(notional_filter.get("minNotional")) or Decimal("0")
    max_notional = as_decimal(notional_filter.get("maxNotional")) or Decimal("0")
    notional = quantity * Decimal(str(price))
    if min_notional > 0 and notional < min_notional:
        raise BelowOrderMinimum(f"Estimated order value is below Binance minimum ${format_decimal(min_notional)}.")
    if max_notional > 0 and notional > max_notional:
        raise ValueError(f"Estimated order value exceeds Binance maximum ${format_decimal(max_notional)}.")


def validate_sell_opening_round_trip(
    symbol_info: dict[str, Any],
    *,
    quantity: Decimal,
    price: float,
    trading_objective: str,
    close_profit_pct: float,
    estimated_fee_rate: float,
) -> None:
    """Reject a SELL opening that cannot produce a valid minimum-size profit close."""
    filters = {
        str(item.get("filterType") or ""): item
        for item in symbol_info.get("filters", [])
        if isinstance(item, dict)
    }
    notional_filter = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL")
    if not isinstance(notional_filter, dict):
        return
    min_notional = as_decimal(notional_filter.get("minNotional")) or Decimal("0")
    if min_notional <= 0:
        return

    opening_price = as_decimal(price)
    profit_pct = as_decimal(close_profit_pct)
    fee_rate = as_decimal(estimated_fee_rate)
    if opening_price is None or opening_price <= 0:
        raise ValueError("Spot opening price must be greater than zero.")
    if profit_pct is None or not Decimal("0") < profit_pct < Decimal("100"):
        raise ValueError("Spot close profit must be between zero and 100 percent.")
    if fee_rate is None or not Decimal("0") <= fee_rate < Decimal("1"):
        raise ValueError("Spot estimated fee rate must be in the range [0, 1).")

    opening_notional = quantity * opening_price
    objective = str(trading_objective or "").strip().lower()
    if objective == "accumulate_cash":
        target_close_notional = opening_notional * (
            Decimal("1") - profit_pct / Decimal("100")
        )
    elif objective == "accumulate_asset":
        # The closing BUY reuses net opening proceeds and must leave room for its own fee.
        target_close_notional = (
            opening_notional * (Decimal("1") - fee_rate) / (Decimal("1") + fee_rate)
        )
    else:
        return

    if target_close_notional < min_notional:
        raise BelowOrderMinimum(
            "Strategy SELL opening is too small to remain closable at its profit target "
            f"under Binance minimum ${format_decimal(min_notional)}."
        )
