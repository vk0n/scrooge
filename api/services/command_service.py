from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from typing import Any

import redis

from core.fee_fuel import FUEL_COMMAND


REDIS_HOST = os.getenv("SCROOGE_REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("SCROOGE_REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("SCROOGE_REDIS_DB", "0"))
CONTROL_QUEUE_KEY = os.getenv("SCROOGE_CONTROL_QUEUE_KEY", "scrooge:control:queue")
COMMAND_STATUS_PREFIX = os.getenv("SCROOGE_COMMAND_STATUS_PREFIX", "scrooge:control:command:")
COMMAND_STATUS_TTL_SECONDS = int(os.getenv("SCROOGE_COMMAND_STATUS_TTL_SECONDS", "86400"))
COMMAND_STALE_AFTER_SECONDS = int(os.getenv("SCROOGE_COMMAND_STALE_AFTER_SECONDS", "20"))
SPOT_ORDER_COMMAND_STALE_AFTER_SECONDS = int(os.getenv("SCROOGE_SPOT_ORDER_COMMAND_STALE_AFTER_SECONDS", "90"))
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


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _client() -> redis.Redis:
    return redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )


def _status_key(command_id: str) -> str:
    return f"{COMMAND_STATUS_PREFIX}{command_id}"


def _apply_status_ttl(pipe: redis.client.Pipeline, status_key: str) -> None:
    if COMMAND_STATUS_TTL_SECONDS > 0:
        pipe.expire(status_key, COMMAND_STATUS_TTL_SECONDS)


def enqueue_control_command(
    action: str,
    requested_by: str | None,
    payload: dict[str, Any] | None = None,
    *,
    command_id: str | None = None,
) -> dict[str, str]:
    normalized_action = action.strip().lower()
    if normalized_action not in SUPPORTED_ACTIONS:
        raise ValueError(f"Unsupported action: {action}")

    resolved_command_id = str(command_id or uuid.uuid4().hex).strip()
    if not resolved_command_id:
        raise ValueError("Command ID is required.")
    created_at = _now_iso()
    status_key = _status_key(resolved_command_id)

    command_payload = {
        "id": resolved_command_id,
        "action": normalized_action,
        "payload": payload or {},
        "requested_by": requested_by or "unknown",
        "created_at": created_at,
    }
    status_payload = {
        "command_id": resolved_command_id,
        "action": normalized_action,
        "status": "pending",
        "message": "",
        "payload": json.dumps(payload or {}),
        "requested_by": requested_by or "unknown",
        "created_at": created_at,
        "updated_at": created_at,
    }

    try:
        client = _client()
        pipe = client.pipeline()
        pipe.hset(status_key, mapping=status_payload)
        _apply_status_ttl(pipe, status_key)
        pipe.rpush(CONTROL_QUEUE_KEY, json.dumps(command_payload))
        pipe.execute()
    except redis.RedisError as exc:
        raise RuntimeError(f"Failed to enqueue control command: {exc}") from exc

    return {
        "command_id": resolved_command_id,
        "status": "pending",
        "queued_at": created_at,
        "action": normalized_action,
    }


def get_command_status(command_id: str) -> dict[str, Any] | None:
    try:
        payload = _client().hgetall(_status_key(command_id))
    except redis.RedisError as exc:
        raise RuntimeError(f"Failed to read control command status: {exc}") from exc

    if not payload:
        return None

    for field_name in ("payload", "result", "trading_status"):
        raw_value = payload.get(field_name)
        if raw_value:
            try:
                payload[field_name] = json.loads(raw_value)
            except json.JSONDecodeError:
                payload[field_name] = raw_value

    status_value = str(payload.get("status", "")).strip().lower()
    if status_value in {"pending", "processing"}:
        updated_at = _parse_iso(payload.get("updated_at"))
        created_at = _parse_iso(payload.get("created_at"))
        reference_ts = updated_at or created_at
        if reference_ts is not None:
            age_seconds = (datetime.now(UTC) - reference_ts.astimezone(UTC)).total_seconds()
            stale_after_seconds = (
                SPOT_ORDER_COMMAND_STALE_AFTER_SECONDS
                if payload.get("action") in {"spot_order", FUEL_COMMAND, "treasury_transfer"}
                else COMMAND_STALE_AFTER_SECONDS
            )
            if age_seconds >= stale_after_seconds:
                payload["confirmation_expired"] = True
                payload["status"] = "failed"
                payload["message"] = (
                    "The instruction sat unanswered on Scrooge's desk for too long. "
                    "He did not acknowledge it in time; the office wire may be down or Scrooge may not be tending the command queue."
                )
                return payload

    return payload
