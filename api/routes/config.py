from __future__ import annotations

import re
from typing import Any

import yaml

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.spot_strategy_config import treasury_strategy_config_from_mapping
from services.config_service import (
    config_write_lock,
    CONFIG_PATH,
    extract_editable_config,
    load_config,
    office_contract,
    uses_daily_sizing,
    parse_draft,
    render_parchment,
    update_editable_config,
    update_treasury_rules_text,
)

router = APIRouter()


class EditableParamsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sl_mult: float | None = Field(default=None, gt=0)
    tp_mult: float | None = Field(default=None, gt=0)
    trail_atr_mult: float | None = Field(default=None, gt=0)
    rsi_extreme_long: float | None = Field(default=None, ge=0, le=100)
    rsi_extreme_short: float | None = Field(default=None, ge=0, le=100)
    rsi_long_open_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_long_qty_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_long_tp_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_long_close_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_short_open_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_short_qty_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_short_tp_threshold: float | None = Field(default=None, ge=0, le=100)
    rsi_short_close_threshold: float | None = Field(default=None, ge=0, le=100)


class EditableIntervalsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    small: str | None = Field(default=None, min_length=2, max_length=6)
    medium: str | None = Field(default=None, min_length=2, max_length=6)
    big: str | None = Field(default=None, min_length=2, max_length=6)

    @field_validator("small", "medium", "big")
    @classmethod
    def validate_interval(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not re.fullmatch(r"[1-9]\d*[mhdw]", normalized):
            raise ValueError("interval must look like 1m, 1h, 4h, 1d, or 1w")
        return normalized


class EditableIndicatorInputsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ema: str | None = Field(default=None)
    rsi: str | None = Field(default=None)
    bb: str | None = Field(default=None)
    atr: str | None = Field(default=None)

    @field_validator("ema", "rsi", "bb", "atr")
    @classmethod
    def validate_mode(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if normalized == "discrete":
            return "closed"
        if normalized == "realtime":
            return "intrabar"
        if normalized not in {"closed", "intrabar"}:
            raise ValueError("indicator input mode must be either closed or intrabar")
        return normalized


class EditableConfigPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    live: bool | None = None
    strategy_mode: str | None = None
    symbol: str | None = Field(default=None, min_length=3, max_length=20)
    leverage: int | None = Field(default=None, ge=1, le=125)
    initial_balance: float | None = Field(default=None, gt=0)
    use_full_balance: bool | None = None
    qty: float | None = Field(default=None, gt=0)
    intervals: EditableIntervalsPayload | None = None
    indicator_inputs: EditableIndicatorInputsPayload | None = None
    params: EditableParamsPayload | None = None

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol cannot be empty")
        if not re.fullmatch(r"[A-Z0-9]{3,20}", normalized):
            raise ValueError("symbol must match [A-Z0-9]{3,20}")
        return normalized

    @field_validator("strategy_mode")
    @classmethod
    def validate_strategy_mode(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if normalized not in {"discrete", "realtime"}:
            raise ValueError("strategy_mode must be either discrete or realtime")
        return normalized


class DraftPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    revision: str = Field(min_length=64, max_length=64)
    raw_text: str | None = None
    values: dict[str, Any] | None = None
    preview: bool


@router.get("")
def get_config() -> dict[str, object]:
    try:
        config = load_config()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"config": config, "path": str(CONFIG_PATH)}


@router.get("/editable")
def get_editable() -> dict[str, object]:
    try:
        config = load_config()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"editable": extract_editable_config(config)}


@router.post("/editable")
def update_editable(payload: EditableConfigPayload) -> dict[str, object]:
    patch = payload.model_dump(exclude_unset=True)
    if not patch:
        raise HTTPException(status_code=422, detail="No editable fields provided")

    try:
        with config_write_lock():
            result = update_editable_config(patch)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result


def _validate_contract(draft: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    contract = EditableConfigPayload.model_validate(draft, strict=True)
    values = contract.model_dump()
    del values["initial_balance"], values["live"]
    if values.get("params"):
        for side in ("long","short"):
            key = f"rsi_{side}_qty_threshold"
            if uses_daily_sizing({**values,"live":current.get("live")}):
                values["params"].pop(key,None)
            elif uses_daily_sizing(current) and key not in draft["params"]:
                values["params"][key] = current["params"][key]
    if set(values) != set(draft):
        raise ValueError("Use only the Futures contract fields; keep all clauses.")
    for key, value in values.items():
        if key != "qty" and value is None:
            raise ValueError(f"{key} is required.")
        if isinstance(value, dict):
            for field, number in value.items():
                if number is None:
                    raise ValueError(f"{key}.{field} is required.")
    if not contract.use_full_balance and contract.qty is None:
        raise ValueError("Set a positive fixed quantity when full balance is off.")
    return values


def _parchment(treasury: bool, payload: DraftPayload | None = None) -> dict[str, Any]:
    try:
        if payload is None:
            return render_parchment(load_config(), treasury=treasury)
        if (payload.raw_text is None) == (payload.values is None):
            raise ValueError("Supply either YAML or clause values.")
        draft = payload.values if payload.values is not None else parse_draft(payload.raw_text or "")
        with config_write_lock():
            current = load_config()
            values = (treasury_strategy_config_from_mapping(draft).as_mapping()
                      if treasury else _validate_contract(draft,current))
            raw = yaml.safe_dump(values, sort_keys=False)
            base = render_parchment(current, treasury=treasury)
            if payload.revision != base["revision"]:
                raise HTTPException(status_code=409, detail="The configuration changed. Reload before editing.")
            key = "rules" if treasury else "editable"
            if payload.preview:
                return {key: values, "raw_text": raw, "revision": base["revision"]}
            if payload.raw_text is None:
                raise ValueError("Seal the reviewed YAML.")
            if values == base[key]:
                return {**base, "updated": False, "restart_required": False}
            if treasury:
                result = update_treasury_rules_text(raw)
            else:
                before = office_contract(current)
                result = update_editable_config({k: v for k, v in values.items() if v != before[k]})
            return {**result, **render_parchment(load_config(), treasury=treasury)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/raw")
def get_raw_config() -> dict[str, Any]:
    return _parchment(False)


@router.post("/raw")
def update_raw_config(payload: DraftPayload) -> dict[str, Any]:
    return _parchment(False, payload)


@router.get("/treasury-rules")
def get_treasury_rules() -> dict[str, Any]:
    return _parchment(True)


@router.post("/treasury-rules")
def update_treasury_rules(payload: DraftPayload) -> dict[str, Any]:
    return _parchment(True, payload)
