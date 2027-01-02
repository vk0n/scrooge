from __future__ import annotations

import json
import math
import os
from datetime import datetime
from typing import Any, Callable
from bot.event_log import emit_event, get_technical_logger
from bot import futures
from core.fee_fuel import FUEL_COMMAND
from core.time_utils import utc_now_iso, utc_now_text

try:
    import redis
    from redis.exceptions import RedisError
except ImportError:  # pragma: no cover - bot image installs redis dependency
    redis = None
    RedisError = Exception


REDIS_HOST = os.getenv("SCROOGE_REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("SCROOGE_REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("SCROOGE_REDIS_DB", "0"))
CONTROL_QUEUE_KEY = os.getenv("SCROOGE_CONTROL_QUEUE_KEY", "scrooge:control:queue")
COMMAND_STATUS_PREFIX = os.getenv("SCROOGE_COMMAND_STATUS_PREFIX", "scrooge:control:command:")
COMMAND_STATUS_TTL_SECONDS = int(os.getenv("SCROOGE_COMMAND_STATUS_TTL_SECONDS", "86400"))
SUPPORTED_ACTIONS = {
    "start",
    "stop",
    "restart",
    "close_position",
    "suggest_trade",
    "update_sl",
    "update_tp",
    "spot_order",
    FUEL_COMMAND,
    "treasury_transfer",
    "spot_entries",
}
TRADE_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
technical_logger = get_technical_logger()


def _now_iso() -> str:
    return utc_now_iso()


def _status_key(command_id: str) -> str:
    return f"{COMMAND_STATUS_PREFIX}{command_id}"


def _apply_status_ttl(pipe: Any, status_key: str) -> None:
    if COMMAND_STATUS_TTL_SECONDS > 0:
        pipe.expire(status_key, COMMAND_STATUS_TTL_SECONDS)


def _log_message(logger: Callable[[str], None] | None, level: str, message: str) -> None:
    if logger is not None:
        logger(message)
        return
    getattr(technical_logger, level, technical_logger.info)(message)


def _as_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _validate_level_update(action: str, new_value: float, position: dict[str, Any]) -> None:
    side = str(position.get("side", "")).lower()
    entry = _as_float(position.get("exchange_entry_price")) or _as_float(position.get("entry"))
    sl = _as_float(position.get("sl"))
    tp = _as_float(position.get("tp"))
    liq_price = _as_float(position.get("exchange_liq_price")) or _as_float(position.get("liq_price"))

    if action == "update_sl":
        if side == "long":
            if liq_price is not None and new_value <= liq_price:
                raise ValueError("SL for long position must stay above liquidation price")
            if tp is not None and new_value >= tp:
                raise ValueError("Safety Net for long position must stay below Treasure Mark")
        elif side == "short":
            if liq_price is not None and new_value >= liq_price:
                raise ValueError("SL for short position must stay below liquidation price")
            if tp is not None and new_value <= tp:
                raise ValueError("Safety Net for short position must stay above Treasure Mark")
    elif action == "update_tp":
        if side == "long":
            if entry is not None and new_value <= entry:
                raise ValueError("TP for long position must be above entry price")
            if sl is not None and new_value <= sl:
                raise ValueError("Treasure Mark for long position must stay above Safety Net")
        if side == "short":
            if entry is not None and new_value >= entry:
                raise ValueError("TP for short position must be below entry price")
            if sl is not None and new_value >= sl:
                raise ValueError("Treasure Mark for short position must stay below Safety Net")


def _normalize_suggested_side(value: Any) -> str | None:
    if value is None:
        return None
    side = str(value).strip().lower()
    return side if side in {"buy", "sell"} else None


def _status_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "trading_enabled": bool(state.get("trading_enabled", True)),
    }
    position = state.get("position")
    if isinstance(position, dict):
        snapshot["position"] = {
            "side": position.get("side"),
            "entry": _as_float(position.get("exchange_entry_price")) or _as_float(position.get("entry")),
            "sl": _as_float(position.get("sl")),
            "tp": _as_float(position.get("tp")),
            "liq_price": _as_float(position.get("exchange_liq_price")) or _as_float(position.get("liq_price")),
            "trail_active": bool(position.get("trail_active", False)),
        }
    else:
        snapshot["position"] = None
    return snapshot


def get_control_client() -> Any | None:
    """
    Create Redis client for bot-side control command polling.
    Returns None when Redis support is unavailable or unreachable.
    """
    if redis is None:
        technical_logger.warning("control_channel_disabled reason=redis_package_missing")
        return None

    client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )
    try:
        client.ping()
    except RedisError as exc:
        technical_logger.warning(
            "control_redis_unavailable host=%s port=%s db=%s error=%s",
            REDIS_HOST,
            REDIS_PORT,
            REDIS_DB,
            exc,
        )
        return None
    return client


def _update_status(client: Any, command_id: str, fields: dict[str, Any], logger: Callable[[str], None] | None) -> None:
    payload = {k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in fields.items()}
    key = _status_key(command_id)
    try:
        pipe = client.pipeline()
        pipe.hset(key, mapping=payload)
        _apply_status_ttl(pipe, key)
        pipe.execute()
    except RedisError as exc:
        _log_message(logger, "warning", f"[CONTROL] Failed to update command status for {command_id}: {exc}")


def report_config_reload(client: Any, pending: list[str], revision: str | None) -> None:
    """A restart can consume several requests, but loads only one configuration."""
    for command_id in pending:
        _update_status(client, command_id, {
            "status": "completed" if revision else "failed",
            "updated_at": _now_iso(),
            "message": "Config loaded." if revision else "Reload encountered an error. Active rules unconfirmed.",
            "result": {"revision": revision},
        }, None)
    pending.clear()


def process_pending_commands(
    client: Any | None,
    state: dict[str, Any],
    save_state_fn: Callable[[dict[str, Any]], None],
    logger: Callable[[str], None] | None = None,
    symbol: str | None = None,
    get_open_position_fn: Callable[[str], Any] | None = None,
    execute_spot_order_fn: Callable[[str], dict[str, Any]] | None = None,
    execute_treasury_transfer_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    pending_restarts: list[str] | None = None,
    set_spot_entries_fn: Callable[[bool, int], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], bool]:
    """
    Consume queued control commands and apply them to bot runtime state.
    Returns updated state and a restart marker (config reload requested).
    """
    if client is None:
        return state, False

    restart_requested = False

    while True:
        try:
            raw_payload = client.lpop(CONTROL_QUEUE_KEY)
        except RedisError as exc:
            _log_message(logger, "warning", f"[CONTROL] Failed to poll command queue: {exc}")
            break

        if raw_payload is None:
            break

        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError:
            _log_message(logger, "warning", f"[CONTROL] Ignoring malformed command payload: {raw_payload}")
            continue

        command_id = str(payload.get("id", "")).strip()
        action = str(payload.get("action", "")).strip().lower()
        command_payload = payload.get("payload")
        if not isinstance(command_payload, dict):
            command_payload = {}
        if not command_id:
            _log_message(logger, "warning", f"[CONTROL] Ignoring command without id: {payload}")
            continue

        _update_status(
            client,
            command_id,
            {"status": "processing", "updated_at": _now_iso(), "message": ""},
            logger,
        )

        if action not in SUPPORTED_ACTIONS:
            _update_status(
                client,
                command_id,
                {
                    "status": "failed",
                    "updated_at": _now_iso(),
                    "message": f"Unsupported action: {action}",
                },
                logger,
            )
            continue

        try:
            was_enabled = bool(state.get("trading_enabled", True))
            event_ts = utc_now_text(TRADE_TIMESTAMP_FORMAT)
            command_result: dict[str, Any] | None = None
            if action in {"suggest_trade", "update_sl", "update_tp", "close_position", "start"}:
                age = (datetime.fromisoformat(_now_iso()) - datetime.fromisoformat(payload["created_at"])).total_seconds()
                if not -5 <= age <= 60:
                    raise ValueError("Expired Futures command")
                if action in {"update_sl", "update_tp", "close_position"}:
                    current = state.get("position") or {}
                    if not current.get("position_id") or current["position_id"] != command_payload.get("position_id"):
                        raise ValueError("The position changed. Refresh Office.")
                    if current.get("open_pending") or current.get("close_pending"):
                        raise ValueError("Order confirmation is pending")
                seen = state.get("futures_commands", [])
                if command_id in seen:
                    raise ValueError("Futures command already processed")
                state["futures_commands"] = [*seen[-255:], command_id]
                save_state_fn(state)
            if action == "start":
                current = state.get("position") or {}
                if state.get("futures_issue") or current.get("open_pending") or current.get("close_pending"):
                    raise ValueError("Resolve the Futures discrepancy before restarting")
                state["futures_review"] = None
                state["trading_enabled"] = True
                message = "I've reopened the floor." if not was_enabled else "I already have the floor open."
                if not was_enabled:
                    emit_event(
                        code="bot_started",
                        category="lifecycle",
                        ts=event_ts,
                        persist_ui=True,
                        symbol=symbol,
                    )
            elif action == "stop":
                state["trading_enabled"] = False
                state["manual_trade_suggestion"] = None
                message = "I've paused new Futures trades." if was_enabled else "I've already paused new Futures trades."
                if was_enabled:
                    emit_event(
                        code="bot_stopped",
                        category="lifecycle",
                        ts=event_ts,
                        persist_ui=True,
                        symbol=symbol,
                    )
            elif action == "restart":
                restart_requested = True
                message = "I'm reloading my rules."
                save_state_fn(state)
                emit_event(
                    code="bot_restarted",
                    category="lifecycle",
                    ts=event_ts,
                    persist_ui=True,
                    symbol=symbol,
                    notify=True,
                )
            elif action == "suggest_trade":
                if state.get("futures_issue") or state.get("futures_review") or state.get("manual_trade_suggestion"):
                    raise ValueError("Review the pending Futures action in Office first")
                if isinstance(state.get("position"), dict):
                    raise ValueError("Cannot suggest a trade while a position is already open")
                exchange_position = get_open_position_fn(symbol) if (get_open_position_fn and symbol) else None
                if isinstance(exchange_position, dict):
                    raise ValueError(
                        "Cannot suggest a trade while the exchange holds an unmanaged live position. "
                        "Please clear it first."
                    )

                requested_side = _normalize_suggested_side(command_payload.get("side"))
                if requested_side is None:
                    raise ValueError("Invalid trade side. Expected 'buy' or 'sell'.")

                resumed_for_suggestion = not bool(state.get("trading_enabled", True))
                if resumed_for_suggestion:
                    state["trading_enabled"] = True
                    emit_event(
                        code="bot_started",
                        category="lifecycle",
                        ts=event_ts,
                        persist_ui=True,
                        symbol=symbol,
                    )

                state["manual_trade_suggestion"] = {
                    "side": requested_side,
                    "requested_at": _now_iso(),
                    "requested_by": str(payload.get("requested_by", "unknown")).strip() or "unknown",
                }
                message = (
                    ("I've reopened the floor. " if resumed_for_suggestion else "")
                    + f"I'll check your {requested_side.upper()} against my risk limits on the next tick."
                )
                emit_event(
                    code="manual_trade_suggested",
                    category="command",
                    ts=event_ts,
                    persist_ui=True,
                    symbol=symbol,
                    side="long" if requested_side == "buy" else "short",
                    requested_by=payload.get("requested_by"),
                )
                # Publish the queued suggestion to runtime state only after its ledger entry is written,
                # so the bot cannot consume it and log an opening ahead of the suggestion itself.
                save_state_fn(state)
            elif action in {"update_sl", "update_tp"}:
                if state.get("futures_issue"):
                    raise ValueError("Wait for Futures reconciliation before changing levels")
                position = state.get("position")
                if not isinstance(position, dict):
                    message = "I have no open position on my books. I left the levels unchanged."
                else:
                    new_value = _as_float(command_payload.get("value"))
                    if new_value is None or new_value <= 0:
                        raise ValueError("Invalid price value. Expected positive number.")
                    _validate_level_update(action, new_value, position)

                    field_name = "sl" if action == "update_sl" else "tp"
                    old_value = _as_float(position.get(field_name))
                    position[field_name] = new_value
                    state["position"] = position
                    save_state_fn(state)
                    message = (
                        f"I moved the {'Safety Net' if field_name == 'sl' else 'Treasure Mark'} "
                        f"from {old_value if old_value is not None else 'n/a'} "
                        f"to {new_value}."
                    )
                    emit_event(
                        code="level_updated",
                        category="risk",
                        ts=event_ts,
                        persist_ui=True,
                        symbol=symbol,
                        side=position.get("side"),
                        level_type=field_name,
                        old_value=old_value,
                        new_value=new_value,
                    )
            elif action == "close_position":
                if not futures.submit_exit(state, symbol):
                    raise ValueError(state.get("futures_issue") or "Exit not confirmed; check Office")
                message = "I placed the closing order. I'm waiting for Binance to confirm the fill."
            elif action == "spot_entries":
                if set_spot_entries_fn is None:
                    raise ValueError("Spot execution is disabled on this bot.")
                age = (datetime.fromisoformat(_now_iso()) - datetime.fromisoformat(payload["created_at"])).total_seconds()
                if not -5 <= age <= 60:
                    raise ValueError("Expired Treasury instruction.")
                command_result = set_spot_entries_fn(command_payload["paused"], command_payload["revision"])
                message = command_result["message"]
            elif action in {"spot_order", FUEL_COMMAND}:
                if execute_spot_order_fn is None:
                    raise ValueError("Spot-order executor is not configured")
                intent_id = str(command_payload.get("intent_id") or "").strip()
                if not intent_id:
                    raise ValueError("Spot-order intent ID is required")
                command_result = execute_spot_order_fn(intent_id)
                side = str(command_result.get("side") or "spot").upper()
                asset = str(command_result.get("asset_symbol") or "asset")
                quantity = _as_float(command_result.get("executed_quantity"))
                message = (
                    f"Binance Spot {side} filled for "
                    f"{quantity if quantity is not None else 'confirmed quantity'} {asset}."
                )
                emit_event(
                    code="spot_order_executed",
                    category="command",
                    ts=event_ts,
                    persist_ui=True,
                    ledger_scope="treasury",
                    ledger_source_ref=(
                        f"portfolio_transaction:{command_result.get('ledger_transaction_id')}"
                        if command_result.get("ledger_transaction_id")
                        else None
                    ),
                    symbol=command_result.get("asset_symbol"),
                    side=command_result.get("side"),
                    quantity=quantity,
                    price=command_result.get("average_price"),
                    quote_symbol=command_result.get("quote_symbol"),
                    order_id=command_result.get("order_id"),
                    intent_id=intent_id,
                    source=command_result.get("source"),
                    swing_id=command_result.get("swing_id"),
                    reason=command_result.get("reason"),
                    strategy_action_type=command_result.get("strategy_action_type"),
                    treasury_intake=command_result.get("treasury_intake"),
                    ledger_transaction_id=command_result.get("ledger_transaction_id"),
                )
            elif action == "treasury_transfer":
                if execute_treasury_transfer_fn is None:
                    raise ValueError("Treasury-transfer executor is not configured")
                command_result = execute_treasury_transfer_fn(command_payload)
                direction = str(command_result.get("direction") or "")
                quantity = _as_float(command_result.get("quantity"))
                amount_text = quantity if quantity is not None else "confirmed"
                if command_result.get("cash_bucket") == "retained":
                    message = (
                        f"Transferred {amount_text} USDT from Retained Cash to the Futures Office."
                        if direction == "to_office"
                        else f"Transferred {amount_text} USDT from the Futures Office to Retained Cash."
                    )
                else:
                    message = (
                        f"Transferred {amount_text} USDT "
                        f"{'to' if direction == 'to_office' else 'from'} the Futures Office."
                    )
                emit_event(
                    code="treasury_office_transfer_executed",
                    category="command",
                    ts=event_ts,
                    persist_ui=True,
                    ledger_scope="treasury",
                    ledger_source_ref=(
                        f"portfolio_transaction:{command_result.get('ledger_transaction_id')}"
                        if command_result.get("ledger_transaction_id")
                        else None
                    ),
                    **command_result,
                )
            else:
                raise ValueError(f"Unsupported action: {action}")

            if action in {"start", "stop"}:
                save_state_fn(state)
        except Exception as exc:  # noqa: BLE001
            emit_event(
                code="command_failed",
                category="error",
                ts=utc_now_text(TRADE_TIMESTAMP_FORMAT),
                level="warning",
                persist_ui=True,
                ledger_scope="treasury" if action in {"spot_order", FUEL_COMMAND, "treasury_transfer", "spot_entries"} else "trades",
                ledger_source_ref=(
                    f"spot_order:{command_payload.get('intent_id')}:failed"
                    if action in {"spot_order", FUEL_COMMAND} else None
                ),
                action=action,
                reason=str(exc),
                symbol=symbol,
            )
            _update_status(
                client,
                command_id,
                {
                    "status": "failed",
                    "updated_at": _now_iso(),
                    "message": f"Failed to apply command: {exc}",
                },
                logger,
            )
            continue

        completed_fields: dict[str, Any] = {
            "status": "completed",
            "updated_at": _now_iso(),
            "message": message,
            "trading_status": _status_snapshot(state),
        }
        if command_result is not None:
            completed_fields["result"] = command_result
        if action == "restart" and pending_restarts is not None:
            pending_restarts.append(command_id)
            completed_fields["status"] = "processing"
        _update_status(
            client,
            command_id,
            completed_fields,
            logger,
        )
        _log_message(logger, "info", f"[CONTROL] Applied command {action} ({command_id})")

    return state, restart_requested
