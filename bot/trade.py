import threading
import time
from typing import Any

from binance.helpers import round_step_size
import numpy as np
from bot.event_log import get_technical_logger

_client = None
technical_logger = get_technical_logger()
_account_cache_lock = threading.RLock()
_cached_balance = None
_cached_balance_updated_at = None


def set_client(client):
    global _client
    _client = client


def _get_client():
    if _client is None:
        raise ValueError("Binance client not initialized. Call set_client().")
    return _client


def clear_runtime_account_cache():
    global _cached_balance, _cached_balance_updated_at
    with _account_cache_lock:
        _cached_balance = None
        _cached_balance_updated_at = None


def set_cached_balance(balance):
    global _cached_balance, _cached_balance_updated_at
    try:
        normalized = float(balance)
    except (TypeError, ValueError):
        return

    with _account_cache_lock:
        _cached_balance = normalized
        _cached_balance_updated_at = time.time()


def get_cached_balance():
    with _account_cache_lock:
        return _cached_balance


def get_cached_balance_age_seconds():
    with _account_cache_lock:
        updated_at = _cached_balance_updated_at
    if updated_at is None:
        return None
    return max(0.0, time.time() - updated_at)


def set_leverage(symbol, leverage):
    """Set leverage for a given symbol"""
    try:
        client = _get_client()
        resp = client.futures_change_leverage(
            symbol=symbol,
            leverage=leverage
        )
        if float(resp["leverage"]) != float(leverage):
            raise ValueError("Unexpected exchange leverage")
        technical_logger.info("leverage_set symbol=%s leverage=%s response=%s", symbol, leverage, resp)
        return True
    except Exception as e:
        technical_logger.exception("leverage_set_failed symbol=%s leverage=%s error=%s", symbol, leverage, e)
        return False


def market_quantity(symbol, quantity):
    """Round down after strategy sizing, including half stakes."""
    info = _get_client().futures_exchange_info()
    contract = next(item for item in info["symbols"] if item["symbol"] == symbol)
    filters = {f["filterType"]: f for f in contract["filters"]}
    lot = filters["LOT_SIZE"]
    market = filters.get("MARKET_LOT_SIZE", {})
    step = max(float(lot["stepSize"]), float(market.get("stepSize", 0)))
    rounded = round_step_size(quantity, step)
    for rule in (lot, market):
        if rounded < float(rule.get("minQty", 0)) or rounded > float(rule.get("maxQty", "inf")):
            raise ValueError("Quantity outside Futures lot limits")
    return rounded


def adjust_qty_to_margin(symbol, qty, price, leverage, buffer=0.95, client=None):
    """
    Adjusts position size to fit available margin with a safety buffer.
    """
    if client is None:
        client = _get_client()
    # Get futures account info
    account_info = client.futures_account()
    available_balance = float(account_info["availableBalance"])  

    # Maximum notional value allowed with available balance
    max_notional = available_balance * leverage * buffer  

    # Max quantity we can afford
    max_qty = max_notional / price  

    # Final adjusted quantity
    final_qty = min(qty, max_qty)

    return final_qty


def compute_qty(symbol, balance, leverage, price, qty=None, use_full_balance=True, live=False):
    """
    Compute the actual position size (qty) for opening a trade.
    - If qty is given explicitly, use it.
    - Otherwise, if use_full_balance, compute maximum qty based on balance, leverage, and price.
    - Round qty and adjust to margin.
    """
    if qty is not None:
        qty_local = qty
    elif use_full_balance:
        qty_local = (balance * leverage) / price
    else:
        qty_local = 0

    if live:
        return adjust_qty_to_margin(symbol, qty_local, price, leverage)
    return round(qty_local, 3) * 0.95


def check_balance():
    client = _get_client()
    balances = client.futures_account_balance()
    for b in balances:
        if b["asset"] == "USDT":
            technical_logger.debug("balance_checked asset=USDT balance=%s", b["balance"])
    return balances


def get_balance(*, prefer_cached=False):
    """
    Fetch USDT balance from Binance Futures account.
    Returns float balance in USDT.
    """
    if prefer_cached:
        cached = get_cached_balance()
        if cached is not None:
            return cached

    client = _get_client()
    balances = client.futures_account_balance()
    for b in balances:
        if b["asset"] == "USDT":
            return float(b["balance"])
    raise ValueError("USDT balance not found")


def can_open_trade(symbol, qty, leverage=10, live=False):
    """Check if there is enough balance to open a trade"""
    usdt_balance = get_balance()
    client = _get_client()
    price = float(client.futures_symbol_ticker(symbol=symbol)["price"])
    required_margin = (price * qty) / leverage
    return usdt_balance >= required_margin and qty > 0


def get_open_position(symbol):
    """Return a fresh One-way position, or None if flat."""
    client = _get_client()
    positions = client.futures_position_information(symbol=symbol)
    if not isinstance(positions, list) or len(positions) > 1:
        raise ValueError("Ambiguous Futures position response")
    if not positions:
        return None
    pos = positions[0]
    if pos["symbol"] != symbol or pos["positionSide"] != "BOTH":
        raise ValueError("Expected a matching One-way Futures position")
    if not np.isfinite(float(pos["positionAmt"])):
        raise ValueError("Invalid Futures quantity")
    return pos if float(pos["positionAmt"]) != 0 else None
