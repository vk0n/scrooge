from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from services.auth_service import require_ws_auth
from services.config_service import load_config
from core.runtime_db import get_ledger_revision
from services.ledger_service import load_ledger, recover_live_ledger
from services.state_service import (
    load_state,
    resolve_balance,
    resolve_daily_market,
    resolve_bot_status,
    resolve_last_price,
    resolve_last_price_updated_at,
    resolve_last_update_timestamp,
    resolve_open_trade_info,
    resolve_trade_status,
    resolve_trading_enabled,
    resolve_futures_guard,
    resolve_trailing_state,
)

router = APIRouter()

WS_PUSH_INTERVAL_SECONDS = float(os.getenv("SCROOGE_WS_PUSH_INTERVAL_SECONDS", "2"))


def _is_live_mode(config: dict[str, Any]) -> bool:
    live_value = config.get("live")
    if live_value is None:
        return True
    if isinstance(live_value, str):
        return live_value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(live_value)


def _default_balance_for_mode(config: dict[str, Any]) -> Any | None:
    return None if _is_live_mode(config) else config.get("initial_balance")


def _build_status_snapshot() -> dict[str, Any]:
    warnings: list[str] = []
    config: dict[str, Any] = {}
    state: dict[str, Any] = {
        "position": None,
        "balance": None,
        "last_price": None,
        "last_price_updated_at": None,
        "bot_status": None,
        "trade_status": None,
        "session_start": None,
        "session_end": None,
        "trading_enabled": True,
    }

    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001
        warnings.append(str(exc))

    try:
        loaded_state, state_warnings = load_state()
        state = loaded_state
        warnings.extend(state_warnings)
    except Exception as exc:  # noqa: BLE001
        warnings.append(str(exc))

    trading_enabled = resolve_trading_enabled(state)
    position = state.get("position")
    last_price = resolve_last_price(state)
    open_trade_info = resolve_open_trade_info(
        position,
        state=state,
        leverage=config.get("leverage"),
        last_price=last_price,
    )
    balance_value = resolve_balance(state, default_balance=_default_balance_for_mode(config))
    if _is_live_mode(config) and balance_value is None:
        warnings.append("Live balance unavailable: exchange balance has not been written to state yet.")

    return {
        "bot_running_status": "running" if trading_enabled else "paused",
        "daily_market": resolve_daily_market(config,state,last_price,balance_value) if _is_live_mode(config) else None,
        "trading_enabled": trading_enabled,
        "futures_guard": resolve_futures_guard(state),
        "balance": balance_value,
        "last_price": last_price,
        "last_price_updated_at": resolve_last_price_updated_at(state),
        "bot_status": resolve_bot_status(state),
        "current_position": open_trade_info["side"] if open_trade_info else None,
        "leverage": config.get("leverage"),
        "symbol": config.get("symbol"),
        "trailing_state": resolve_trailing_state(position, open_trade_info=open_trade_info),
        "trade_status": resolve_trade_status(state),
        "open_trade_info": open_trade_info,
        "last_update_timestamp": resolve_last_update_timestamp(state),
        "warnings": warnings,
    }


def _resolve_ledger_limit(raw_value: str | None) -> int:
    try:
        parsed = int(raw_value or "100")
    except ValueError:
        return 100
    return max(1, min(parsed, 100))


async def _authorize_stream(websocket: WebSocket) -> bool:
    if require_ws_auth(websocket):
        return True
    await websocket.close(code=4401, reason="Unauthorized")
    return False


async def _stream_status(websocket: WebSocket) -> None:
    await websocket.send_json(
        {
            "type": "hello",
            "mode": "live",
            "message": "Scrooge control WS connected",
            "timestamp": datetime.now(UTC).isoformat(),
            "push_interval_seconds": WS_PUSH_INTERVAL_SECONDS,
        }
    )

    while await _authorize_stream(websocket):
        now_iso = datetime.now(UTC).isoformat()
        await websocket.send_json(
            {
                "type": "status",
                "timestamp": now_iso,
                "data": _build_status_snapshot(),
            }
        )
        await asyncio.sleep(max(0.5, WS_PUSH_INTERVAL_SECONDS))


def _read_live_ledger(
    scope: str, limit: int, last_revision: int | None,
) -> tuple[int, dict[str, Any] | None]:
    recover_live_ledger()
    revision = get_ledger_revision()
    if last_revision == revision:
        return revision, None
    return revision, load_ledger(scope=scope, limit=limit, recover=False)


async def _stream_ledger(websocket: WebSocket) -> None:
    scope = str(websocket.query_params.get("scope") or "all").strip().lower()
    if scope not in {"all", "trades", "treasury"}:
        scope = "all"
    limit = _resolve_ledger_limit(websocket.query_params.get("limit"))
    await websocket.send_json(
        {
            "type": "hello",
            "mode": "ledger",
            "timestamp": datetime.now(UTC).isoformat(),
            "push_interval_seconds": WS_PUSH_INTERVAL_SECONDS,
        }
    )
    last_revision: int | None = None
    last_payload: dict[str, Any] | None = None
    clock = asyncio.get_running_loop().time
    next_heartbeat = clock() + 25
    interval = max(0.5, WS_PUSH_INTERVAL_SECONDS)
    while await _authorize_stream(websocket):
        try:
            last_revision, ledger_data = await asyncio.to_thread(_read_live_ledger, scope, limit, last_revision)
        except Exception as exc:  # noqa: BLE001
            last_revision = None
            ledger_data = {
                "scope": scope,
                "entries": [],
                "returned_entries": 0,
                "total_entries": 0,
                "has_earlier": False,
                "next_cursor": None,
                "warnings": [str(exc)],
            }
        if ledger_data is not None and ledger_data != last_payload:
            if not await _authorize_stream(websocket):
                return
            await websocket.send_json(
                {
                    "type": "ledger",
                    "timestamp": datetime.now(UTC).isoformat(),
                    "data": ledger_data,
                }
            )
            last_payload = ledger_data
            next_heartbeat = clock() + 25
        elif clock() >= next_heartbeat:
            await websocket.send_json({"type": "heartbeat"})
            next_heartbeat = clock() + 25
        try:
            message = await asyncio.wait_for(websocket.receive(), timeout=interval)
            if message["type"] == "websocket.disconnect":
                return
        except TimeoutError:
            pass


@router.websocket("/status")
async def websocket_status(websocket: WebSocket) -> None:
    if not await _authorize_stream(websocket):
        return

    await websocket.accept()
    try:
        await _stream_status(websocket)
    except WebSocketDisconnect:
        return
    except RuntimeError:
        # Socket may already be closed by client.
        return


@router.websocket("/ledger")
async def websocket_ledger(websocket: WebSocket) -> None:
    if not await _authorize_stream(websocket):
        return

    await websocket.accept()
    try:
        await _stream_ledger(websocket)
    except WebSocketDisconnect:
        return
    except RuntimeError:
        return
