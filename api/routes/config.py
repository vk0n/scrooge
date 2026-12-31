from __future__ import annotations

from typing import Any

import yaml

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from core.spot_strategy_config import treasury_strategy_config_from_mapping
from services.futures_contract import EditableConfigPayload, validate_contract
from services.config_service import (
    config_write_lock,
    CONFIG_PATH,
    extract_editable_config,
    load_config,
    office_contract,
    parse_draft,
    render_parchment,
    update_editable_config,
    update_treasury_rules_text,
)

router = APIRouter()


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
                      if treasury else validate_contract(draft,current))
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
