"""Live USD-M One-way execution. Only the runtime loop owns position transitions."""
from __future__ import annotations

import os
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from uuid import uuid4

from bot import event_log, trade
from bot.state import save_state
from core import runtime_db as db
from core.event_store import build_event_record
from core.time_utils import utc_now_text, utc_text_from_timestamp

FORMAT = "%Y-%m-%d %H:%M:%S"
TERMINAL = {"FILLED", "EXPIRED", "EXPIRED_IN_MATCH", "CANCELED", "REJECTED"}
logger = event_log.get_technical_logger()


class Unresolved(ValueError):
    """Insufficient proof for a lifecycle transition. Never retry a POST on this basis."""


def _require(condition, message):
    if not condition:
        raise Unresolved(message)


def _decimal(value):
    number = Decimal(str(value))
    _require(number.is_finite(), "Non-finite exchange value")
    return number


def _persist(state, **changes):
    updated = dict(state, **changes)
    save_state(updated, strict=True)
    state.update(updated)


def _issue(state, message):
    repeated = state.get("futures_issue") == message
    _persist(state, futures_issue=message, manual_trade_suggestion=None)
    if repeated:
        return
    event_log.emit_event(code="futures_reconciliation", category="error", level="warning", persist_ui=True,
                         ts=utc_now_text(FORMAT), notify=True, runtime_mode="live",
                         ui_message=f"Futures entries blocked: {message}.")


def _commit(state, position, payload, ts, *, history=None, pause=False):
    context = dict(payload, position_id=(position or history)["position_id"])
    code = context.pop("code")
    category = context.pop("category", "trade")
    level = context.pop("level", "info")
    notify = context.pop("notify", True)
    message = context.pop("ui_message", None) or event_log._render_ui_message(code, context)
    event = build_event_record(ts=ts, level=level, code=code, category=category,
                               ui_message=message, notify=notify, context=context, runtime_mode="live")
    updated = dict(state, position=position, futures_issue=None, manual_trade_suggestion=None)
    if pause:
        updated.update(trading_enabled=False, futures_review="External exit confirmed. Review before reopening.")
    # Never publish an empty position in memory before its journal transaction commits.
    with db.runtime_db_transaction(write=True) as tx:
        if history is not None:
            db.append_trade_history_row(history, path=tx)
        save_state(updated, connection=tx)
        db.append_event_record(event, path=tx)
        db.append_ui_log_entry(ts, f"[{ts}] {message}", path=tx, entry_id=event["event_id"],
                               code=code, tone=event_log._event_tone(code, context),
                               message=message, context=context)
    state.update(updated)
    if event_log.dispatch_event_push is not None:
        try:
            event_log.dispatch_event_push(event)
        except Exception:
            logger.exception("futures_notification_failed code=%s", code)


def _matches(position, observed):
    if not observed:
        return False
    amount = _decimal(observed["positionAmt"])
    expected = "long" if amount > 0 else "short"
    return (expected == position["side"] and abs(amount) == _decimal(position["size"])
            and abs(_decimal(observed["entryPrice"]) - _decimal(position["entry"])) <= Decimal("0.00000001"))


def _preflight(state, position, opening):
    _require(position["side"] in {"long", "short"}, "Invalid position direction")
    symbol = position["symbol"]
    client = trade._get_client()
    _require(client.futures_get_position_mode()["dualSidePosition"] is False,
             "Only One-way Futures mode is supported")
    if opening:
        _require(not state.get("position") and not state.get("futures_issue")
                 and not state.get("futures_review") and state.get("trading_enabled", True),
                 "Futures entries blocked")
        _require(client.futures_get_open_orders(symbol=symbol) == []
                 and client.futures_get_open_algo_orders(symbol=symbol) == [],
                 "Outstanding Futures orders require review")
        position["size"] = trade.market_quantity(symbol, position["size"])
    observed = trade.get_open_position(symbol)
    if opening:
        if observed:
            state.update(trading_enabled=False, futures_review="Review the unmanaged position before reopening.")
            raise Unresolved("Unexpected exchange position before entry")
    else:
        _require(_matches(position, observed), "Exchange position changed before exit")
    qty = _decimal(position["size"])
    _require(qty > 0, "Invalid order size")
    if opening:
        _require(trade.set_leverage(symbol, position["leverage"]), "Unable to verify leverage")
    return client, qty


def _submit(state, position, *, opening):
    try:
        client, qty = _preflight(state, position, opening)
    except Unresolved as exc:
        _issue(state, str(exc))
        return False
    except Exception:
        logger.exception("futures_preflight_failed")
        _issue(state, "Futures preflight failed; order not submitted")
        return False
    symbol = position["symbol"]
    side = "BUY" if (position["side"] == "long") == opening else "SELL"
    key = "open" if opening else "close"
    ref = "sc" + key[0] + uuid4().hex
    pending = dict(position, **{key + "_pending": True, key + "_client_id": ref,
                                key + "_requested_at": utc_now_text(FORMAT)})
    _persist(state, position=pending, manual_trade_suggestion=None)
    try:
        response = client.futures_create_order(
            symbol=symbol, side=side, type="MARKET", quantity=format(qty, "f"),
            positionSide="BOTH", newClientOrderId=ref,
            **({} if opening else {"reduceOnly": "true"}),
        )
        order_id = int(response["orderId"])
    except Exception as exc:
        # Only explicit, definitive rejections can release a submitted intent.
        if getattr(exc, "code", None) in {-1013, -1111, -2010, -2019, -2022, -4003, -4164}:
            _persist(state, position=None if opening else _without_pending(position, "close"))
            _issue(state, f"Rejected Futures {key} ({exc.code})")
            return False
        logger.exception("futures_submission_unknown ref=%s", ref)
        _issue(state, f"Awaiting exchange confirmation for {ref}")
        return False
    _persist(state, position=dict(pending, **{"pending_" + key + "_order_id": order_id}))
    return True


def submit_entry(state, symbol, position, leverage, event):
    position = dict(position, symbol=symbol, leverage=leverage, position_id=uuid4().hex,
                    pending_open_event=event)
    if os.getenv("SCROOGE_FUTURES_EMERGENCY_STOP") == "1":
        position["emergency_sl"] = position["sl"]
    return _submit(state, position, opening=True)


def submit_exit(state, symbol, *, reason="manual_close", event=None, details=None):
    position = state.get("position")
    if not position or position.get("symbol") != symbol:
        _issue(state, "No verified position for this symbol")
        return False
    if position.get("open_pending") or position.get("close_pending"):
        return False
    pending = dict(position, pending_close_event=event or {"code": "trade_closed_manual"},
                   pending_close_trade=details or {"exit_reason": reason})
    return _submit(state, pending, opening=False)


def _without_pending(position, key):
    return {k: v for k, v in position.items()
            if not k.startswith("pending_" + key + "_")
            and k not in {key + "_requested_at", key + "_pending", key + "_client_id"}}


def _order(symbol, position, key):
    order_id = position.get("pending_" + key + "_order_id")
    ref = position.get(key + "_client_id")
    _require(order_id or ref, "Legacy pending order without an identifier")
    query = {"orderId": order_id} if order_id else {"origClientOrderId": ref}
    order = trade._get_client().futures_get_order(symbol=symbol, **query)
    opening = key == "open"
    side = "BUY" if (position["side"] == "long") == opening else "SELL"
    _require(order["symbol"] == symbol and order["side"] == side and order["positionSide"] == "BOTH"
             and (not ref or order["clientOrderId"] == ref)
             and (not order_id or int(order["orderId"]) == int(order_id)), "Order identity mismatch")
    _require(order["status"] in TERMINAL, "Order still pending")
    return order


def _fills(symbol, **query):
    rows = trade._get_client().futures_account_trades(symbol=symbol, limit=1000, **query)
    unique = {}
    for row in rows:
        _require(row["symbol"] == symbol and row["positionSide"] == "BOTH"
                 and _decimal(row["qty"]) > 0 and _decimal(row["price"]) > 0,
                 "Invalid Futures execution")
        _require(int(row["time"]) > 0, "Missing execution time")
        key = int(row["id"])
        _require(key not in unique or unique[key] == row, "Conflicting execution IDs")
        unique[key] = row
    return [unique[k] for k in sorted(unique)]


def _qty(rows):
    return sum((_decimal(r["qty"]) for r in rows), Decimal(0))


def _price(rows):
    return sum(_decimal(r["qty"]) * _decimal(r["price"]) for r in rows) / _qty(rows)


def _fee(rows):
    _require(all(r["commissionAsset"] == "USDT" or not _decimal(r["commission"]) for r in rows),
             "Non-USDT fee needs conversion before settlement")
    return sum((_decimal(r["commission"]) for r in rows), Decimal(0))


def _order_fills(symbol, order):
    rows = _fills(symbol, orderId=order["orderId"])
    _require(rows and len(rows) < 1000 and _qty(rows) == _decimal(order["executedQty"])
             and all(r["side"] == order["side"] and r["orderId"] == order["orderId"] for r in rows),
             "Waiting for complete order fills")
    return rows


def _entry(state, p, observed):
    order = _order(p["symbol"], p, "open")
    if not _decimal(order["executedQty"]):
        _require(not observed and order["status"] != "FILLED", "Unresolved zero execution")
        _persist(state, position=None, futures_issue=None)
        return
    rows = _order_fills(p["symbol"], order)
    qty = _qty(rows)
    _require(qty <= _decimal(p["size"]), "Unexpected entry quantity")
    _require(all(_decimal(r["realizedPnl"]) == 0 for r in rows), "Entry reduced an existing position")
    try:
        entry_fee = float(_fee(rows))
    except Unresolved:
        # An unconverted commission must not disable management of an open position.
        entry_fee = None
    ts = utc_text_from_timestamp(rows[-1]["time"], FORMAT)
    active = _without_pending(p, "open")
    active.update(entry=float(_price(rows)), size=float(qty), entry_order_id=order["orderId"],
                  entry_client_id=order.get("clientOrderId"),
                  entry_last_fill=int(rows[-1]["id"]), entry_fee_paid=entry_fee,
                  entry_fills=[{k: r[k] for k in ("id", "commissionAsset", "commission")} for r in rows],
                  entry_time=ts, time=ts, entry_execution_time=ts)
    active["margin_used"] = float(_price(rows) * qty / _decimal(p["leverage"]))
    payload = dict(p.get("pending_open_event") or {"code": "trade_opened"},
                   symbol=p["symbol"], side=p["side"], entry=active["entry"],
                   size=active["size"], fee=active["entry_fee_paid"])
    _commit(state, active, payload, ts)


def _exit_rows(p):
    # Include the last opening fill as a boundary: never adopt a neighbouring trade.
    symbol = p["symbol"]
    anchor = p.get("entry_last_fill")
    if anchor is None:
        _require(p.get("entry_order_id"), "Cannot establish entry fill boundary")
        opening = _order(symbol, dict(p, pending_open_order_id=p["entry_order_id"]), "open")
        entries = _order_fills(symbol, opening)
        _require(_qty(entries) == _decimal(p["size"]), "Entry history differs from local size")
        anchor = int(entries[-1]["id"])
        p["entry_fee_paid"] = float(_fee(entries))
        p["entry_last_fill"] = anchor
    rows = _fills(symbol, fromId=anchor)
    _require(rows and int(rows[0]["id"]) == anchor and rows[0]["orderId"] == p["entry_order_id"],
             "Cannot verify opening execution")
    _require(len(rows) < 1000, "Execution window truncated")
    closing = []
    original = _decimal(p.get("initial_size", p["size"]))
    side = "BUY" if p["side"] == "short" else "SELL"
    total = Decimal(0)
    for row in rows[1:]:
        _require(row["side"] == side, "External addition or reversal requires review")
        closing.append(row)
        total += _decimal(row["qty"])
        _require(total <= original, "Reversal crosses position boundary")
        if total == original:
            break  # Subsequent fills belong to another position, even in the same second.
    return closing


def _emergency_stop(state, p, observed=None):
    """Fixed initial SL on mark price. Never replace a stop after an ambiguous POST."""
    if not p.get("emergency_sl"):
        return None
    client = trade._get_client()
    ref = "sg" + p["position_id"]
    short = p["side"] == "short"
    side = "BUY" if short else "SELL"
    if not p.get("stop_client_id"):
        if not observed:
            return None
        contract = next(item for item in client.futures_exchange_info()["symbols"]
                        if item["symbol"] == p["symbol"])
        tick = _decimal(next(f["tickSize"] for f in contract["filters"] if f["filterType"] == "PRICE_FILTER"))
        trigger = (_decimal(p["emergency_sl"]) / tick).to_integral_value(
            rounding=ROUND_FLOOR if short else ROUND_CEILING) * tick
        mark, liq = _decimal(observed["markPrice"]), _decimal(observed["liquidationPrice"])
        _require(trigger > 0 and (mark < trigger < liq if short else liq < trigger < mark),
                 "Emergency SL outside mark-to-liquidation range; local exits only")
        p.update(stop_client_id=ref, stop_trigger=format(trigger, "f"), stop_status="UNCONFIRMED")
        _persist(state, position=p)
        client.futures_create_algo_order(
            symbol=p["symbol"], side=side, positionSide="BOTH", type="STOP_MARKET", algoType="CONDITIONAL",
            quantity=format(_decimal(p["size"]), "f"), reduceOnly="true", triggerPrice=p["stop_trigger"],
            workingType="MARK_PRICE", clientAlgoId=ref,
        )
    _require(p["stop_client_id"] == ref, "Unknown emergency stop owner")
    info = client.futures_get_algo_order(clientAlgoId=ref)
    _require(info["clientAlgoId"] == ref and info["symbol"] == p["symbol"]
             and info["side"] == side and info["positionSide"] == "BOTH"
             and info["orderType"] == "STOP_MARKET" and info["workingType"] == "MARK_PRICE"
             and info["reduceOnly"] is True and _decimal(info["triggerPrice"]) == _decimal(p["stop_trigger"]),
             "Emergency stop identity mismatch")
    status = info["algoStatus"]
    p["stop_status"] = status
    if observed:
        _require(status == "NEW" and _decimal(info["quantity"]) == _decimal(p["size"]),
                 "Emergency stop coverage unconfirmed; check exchange")
    else:
        if status == "NEW":
            client.futures_cancel_algo_order(clientAlgoId=ref)
            raise Unresolved("Verifying emergency stop cancellation")
        _require(status in {"CANCELED", "EXPIRED", "REJECTED", "FINISHED"},
                 "Emergency stop still pending")
    return info.get("actualOrderId")


def _settle(state, p, rows, order):
    symbol = p["symbol"]
    stop_order_id = _emergency_stop(state, p)
    ids = list(dict.fromkeys(r["orderId"] for r in rows))
    internal = order is not None and ids == [order["orderId"]]
    if internal:
        _require(order["status"] in TERMINAL, "Exit order still active")
        details = p.get("pending_close_trade") or {}
        reason = details.get("exit_reason", "manual_close")
        event = dict(p.get("pending_close_event") or {"code": "trade_closed_manual"})
    else:
        reason = "emergency_stop" if str(stop_order_id) in {str(i) for i in ids} else "external_close"
        for oid in ids:
            info = trade._get_client().futures_get_order(symbol=symbol, orderId=oid)
            _require(info["symbol"] == symbol and info["orderId"] == oid
                     and info["status"] in TERMINAL and _decimal(info["executedQty"]) ==
                     _qty([r for r in rows if r["orderId"] == oid]), "Unverified external exit")
            ref = info["clientOrderId"]
            if ref.startswith("autoclose-"):
                reason = "liquidation"
            elif ref == "adl_autoclose":
                reason = "adl"
        event = {"code": "trade_liquidated" if reason == "liquidation" else "trade_closed_external"}
    gross = sum(_decimal(r["realizedPnl"]) for r in rows)
    _require(p.get("entry_fee_paid") is not None, "Missing USDT entry fee; review required")
    entry_fee = _decimal(p["entry_fee_paid"])
    exit_fee = _fee(rows)
    net = gross - entry_fee - exit_fee
    margin = _decimal(p["entry"]) * _qty(rows) / _decimal(p["leverage"])
    ts = utc_text_from_timestamp(rows[-1]["time"], FORMAT)
    history = dict(_without_pending(p, "close"), size=float(_qty(rows)), exit=float(_price(rows)),
                   exit_time=ts, exit_execution_time=ts, exit_reason=reason,
                   exit_execution_qty=float(_qty(rows)), exit_order_id=ids[-1], exit_order_ids=ids,
                   exit_fill_ids=[r["id"] for r in rows], entry_fee=float(entry_fee), exit_fee=float(exit_fee),
                   fee=float(entry_fee + exit_fee), gross_pnl=float(gross), net_pnl=float(net),
                   margin_used=float(margin), roi_pct=float(net * 100 / margin))
    if internal:
        history["exit_client_id"] = order.get("clientOrderId")
        history.update({k: details[k] for k in ("via_tail_guard", "exit_rsi", "exit_threshold") if k in details})
    history["pnl_basis"] = "realizedPnl_minus_execution_commissions"
    event.update(symbol=symbol, side=p["side"], exit=history["exit"], net_pnl=history["net_pnl"],
                 roi_pct=history["roi_pct"])
    if not internal:
        event["ui_message"] = (f"{symbol} {p['side']} {reason.replace('_', ' ')} at {history['exit']:.8g}. "
                               f"Trade PnL after execution fees: {net:+.2f} USDT. Futures entries paused.")
    _commit(state, None, event, ts, history=history, pause=not internal)


def _reconcile(state, symbol, leverage, observed):
    p = state.get("position")
    if not p:
        if observed:
            state.update(trading_enabled=False, futures_review="Review the unmanaged position before reopening.")
            raise Unresolved("Unmanaged exchange position")
        return
    p = dict(p)
    if observed and (_decimal(observed["positionAmt"]) > 0) != (p["side"] == "long"):
        state.update(trading_enabled=False, futures_review="Exchange direction changed. Review before reopening.")
        raise Unresolved("Exchange side differs from local position")
    # Existing positions from before the rollout have an exchange entry ID, but no UUID.
    p.setdefault("symbol", symbol)
    p.setdefault("leverage", leverage)
    p.setdefault("position_id", uuid4().hex)
    _require(p["symbol"] == symbol and float(p["leverage"]) == float(leverage),
             "Symbol or leverage changed during an open trade")
    if p.get("open_pending"):
        _entry(state, p, observed)
        p = state.get("position")
        if not p:
            return
        p = dict(p)
    order = None
    if p.get("close_pending"):
        order = _order(symbol, p, "close")
        executed = _decimal(order["executedQty"])
        if executed == 0 and order["status"] != "FILLED" and _matches(p, observed):
            _persist(state, position=_without_pending(p, "close"), futures_issue=None)
            return
        _require(0 <= executed <= _decimal(p["size"]) and
                 (executed or order["status"] != "FILLED"), "Exit execution not verified")
    if not order and _matches(p, observed):
        state["position"] = p
        _emergency_stop(state, p, observed)
        return
    remaining = abs(_decimal(observed["positionAmt"])) if observed else Decimal(0)
    rows = _exit_rows(p)
    original = _decimal(p.get("initial_size", p["size"]))
    _require(rows and (_qty(rows) == original or _qty(rows) + remaining == original),
             "Position change without matching fills")
    if order:
        _require(_qty([r for r in rows if r["orderId"] == order["orderId"]]) == executed,
                 "Awaiting all exit executions")
    if observed and _qty(rows) == original:
        _require(not order or not executed, "Awaiting flat after exit")
        _settle(state, p, rows, None)
        raise Unresolved("Unmanaged exchange position after exit")
    if observed:
        p.update(initial_size=float(original), size=float(remaining),
                 margin_used=float(remaining * _decimal(p["entry"]) / _decimal(p["leverage"])))
        _require(_matches(p, observed), "Unexpected change of side or entry")
        _persist(state, position=_without_pending(p, "close"), futures_issue=None)
        _emergency_stop(state, state["position"], observed)
        return
    _settle(state, p, rows, order)


def reconcile(state, symbol, leverage):
    """A fresh REST snapshot and the fill journal, never a bare WS flat, advance state."""
    try:
        observed = trade.get_open_position(symbol)
        now = utc_now_text(FORMAT)
        raw = observed or {}
        snapshot = dict(symbol=symbol, position_amt=float(raw.get("positionAmt", 0)),
                        position_side=raw.get("positionSide"), updated_at=now, source="rest_reconciliation")
        for name, key in (("entry_price", "entryPrice"), ("liq_price", "liquidationPrice"),
                          ("mark_price", "markPrice"), ("unrealized_pnl", "unRealizedProfit"),
                          ("break_even_price", "breakEvenPrice"), ("isolated_margin", "isolatedWallet")):
            snapshot[name] = float(raw[key]) if raw.get(key) is not None else None
        state["exchange_position"] = snapshot
        _reconcile(state, symbol, leverage, observed)
        if observed and state.get("position"):
            p = state["position"]
            p.update({"exchange_" + k: v for k, v in snapshot.items() if k not in {"source", "symbol"}})
            p["exchange_position_updated_at"] = now
        state["futures_issue"] = None
        save_state(state, strict=True)
    except Exception as exc:
        logger.warning("futures_reconciliation_pending symbol=%s error=%s", symbol, exc)
        _issue(state, str(exc) if isinstance(exc, Unresolved) else "Cannot verify Futures state")
