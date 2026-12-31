"""Office contract validation shared by personal and workspace configurations."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config_service import uses_daily_sizing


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


def validate_contract(draft: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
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
