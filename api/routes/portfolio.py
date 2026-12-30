from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from services.auth_service import request_auth_actor
from services.portfolio_service import (
    create_bargain_close_preview,
    create_custody_transfer,
    create_fee_fuel_preview,
    create_portfolio_transaction,
    create_spot_order_preview,
    get_spot_order_intent,
    load_portfolio_asset_transactions,
    load_portfolio_asset_ledger,
    load_portfolio_bargain_ledger,
    load_portfolio_snapshot,
    spot_bargain_map,
    release_portfolio_retained_cash,
    transfer_portfolio_retained_cash,
    treasury_transfer_enabled,
    set_portfolio_transaction_status,
    update_portfolio_asset_policy,
    update_portfolio_cash_policy,
)
from services.spot_order_service import queue_spot_order_intent
from services.command_service import enqueue_control_command
from services.system_service import get_service_status

router = APIRouter()


class PortfolioTransactionRequest(BaseModel):
    tx_type: Literal["buy", "sell", "deposit", "withdraw", "adjustment"]
    asset_symbol: str = Field(..., min_length=1, max_length=24)
    quantity: float = Field(..., gt=0)
    price: float | None = Field(default=None, gt=0)
    quote_symbol: str = Field(default="USDT", min_length=1, max_length=24)
    fee_amount: float | None = Field(default=None, ge=0)
    fee_asset: str | None = Field(default=None, max_length=24)
    executed_at: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)
    custody_location: Literal["unassigned", "binance", "cold_storage"] = "unassigned"


class CustodyTransferRequest(BaseModel):
    asset_symbol: str = Field(..., min_length=1, max_length=24)
    quote_symbol: str = Field(default="USDT", min_length=1, max_length=24)
    quantity: float = Field(..., gt=0)
    source_custody: Literal["unassigned", "binance", "cold_storage"]
    destination_custody: Literal["unassigned", "binance", "cold_storage"]
    executed_at: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)


class PortfolioTransactionStatusRequest(BaseModel):
    status: Literal["settled", "voided"]


class PortfolioAssetPolicyRequest(BaseModel):
    quote_symbol: str = Field(default="USDT", min_length=1, max_length=24)
    target_quantity: float = Field(..., gt=0)
    minimum_holding_pct: float = Field(..., ge=0, le=100)
    trading_objective: Literal["accumulate_cash", "accumulate_asset"] = "accumulate_cash"


class PortfolioCashPolicyRequest(BaseModel):
    free_cash_retention_pct: float = Field(..., ge=0, le=100)


class ProtectedCashReleaseRequest(BaseModel):
    quantity: float = Field(..., gt=0)


class ProtectedCashTransferRequest(BaseModel):
    direction: Literal["to_retained", "to_spendable"]
    quantity: float = Field(..., gt=0)


class SpotOrderPreviewRequest(BaseModel):
    asset_symbol: str = Field(..., min_length=1, max_length=24)
    quote_symbol: str = Field(default="USDT", min_length=1, max_length=24)
    side: Literal["buy", "sell"]
    quantity: float = Field(..., gt=0)
    treasury_intake: bool = False
    use_protected_cash: bool = False


class BargainClosePreviewRequest(BaseModel):
    use_protected_cash: bool = False


class FeeFuelPreviewRequest(BaseModel):
    budget_quote: float = Field(gt=0, allow_inf_nan=False)


class SpotOrderExecuteRequest(BaseModel):
    confirmation: Literal["CONFIRM_SPOT_ORDER"]


class TreasuryTransferRequest(BaseModel):
    direction: Literal["to_office", "from_office"]
    quantity: float = Field(..., gt=0)
    confirmation: Literal["CONFIRM_TREASURY_TRANSFER"]
    use_protected_cash: bool = False
    cash_bucket: Literal["spendable", "retained", "mixed"] = "spendable"


@router.get("")
def get_portfolio(transaction_offset: int = Query(default=0, ge=0)) -> dict[str, object]:
    try:
        payload, warnings = load_portfolio_snapshot(transaction_offset=transaction_offset)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/transactions")
def add_portfolio_transaction(data: PortfolioTransactionRequest) -> dict[str, object]:
    try:
        payload, warnings = create_portfolio_transaction(data.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/custody-transfers")
def add_custody_transfer(data: CustodyTransferRequest) -> dict[str, object]:
    try:
        payload, warnings = create_custody_transfer(data.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/assets/{asset_symbol}/policy")
def update_asset_policy(asset_symbol: str, data: PortfolioAssetPolicyRequest) -> dict[str, object]:
    try:
        payload, warnings = update_portfolio_asset_policy(asset_symbol, data.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/cash-policy")
def update_cash_policy(data: PortfolioCashPolicyRequest) -> dict[str, object]:
    try:
        payload, warnings = update_portfolio_cash_policy(data.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/cash-policy/release")
def release_protected_cash(data: ProtectedCashReleaseRequest) -> dict[str, object]:
    try:
        payload, warnings = release_portfolio_retained_cash(data.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/cash-policy/transfer")
def transfer_protected_cash(data: ProtectedCashTransferRequest) -> dict[str, object]:
    try:
        payload, warnings = transfer_portfolio_retained_cash(data.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.get("/assets/{asset_symbol}/transactions")
def get_asset_transactions(
    asset_symbol: str,
    quote_symbol: str = Query(default="USDT", min_length=1, max_length=24),
    transaction_offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    try:
        return load_portfolio_asset_transactions(
            asset_symbol,
            quote_symbol=quote_symbol,
            transaction_offset=transaction_offset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/assets/{asset_symbol}/ledger")
def get_asset_ledger(
    asset_symbol: str,
    quote_symbol: str = Query(default="USDT", min_length=1, max_length=24),
    entry_filter: Literal["all", "open", "closed"] = Query(default="all", alias="filter"),
    entry_offset: int = Query(default=0, ge=0),
    sort_by: Literal["date", "pnl"] = Query(default="date", alias="sort"),
    sort_direction: Literal["asc", "desc"] = Query(default="desc", alias="direction"),
) -> dict[str, object]:
    try:
        return load_portfolio_asset_ledger(
            asset_symbol,
            quote_symbol=quote_symbol,
            entry_filter=entry_filter,
            entry_offset=entry_offset,
            sort_by=sort_by,
            sort_direction=sort_direction,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/bargains")
def get_bargain_ledger(
    phase: Literal["All","Static","Adaptive","Armed"] = "All",
    search: str = "",
    entry_filter: Literal["all", "open", "closed"] = Query(default="all", alias="filter"),
    entry_offset: int = Query(default=0, ge=0),
    sort_by: Literal["date", "pnl","goal","age","distance","armed","committed"] = Query(default="date", alias="sort"),
    sort_direction: Literal["asc", "desc"] = Query(default="desc", alias="direction"),
) -> dict[str, object]:
    try:
        return load_portfolio_bargain_ledger(
            phase=phase,
            search=search,
            entry_filter=entry_filter,
            entry_offset=entry_offset,
            sort_by=sort_by,
            sort_direction=sort_direction,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/bargains/{swing_id}/map")
def get_bargain_map(swing_id: str, history: bool = False):
    result = spot_bargain_map(swing_id, history=history)
    if result is None:
        raise HTTPException(status_code=404, detail="Bargain unavailable.")
    return result


@router.post("/bargains/{swing_id}/close-preview")
def preview_bargain_close(
    swing_id: str,
    data: BargainClosePreviewRequest,
) -> dict[str, object]:
    try:
        return create_bargain_close_preview(
            swing_id,
            use_protected_cash=data.use_protected_cash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/transactions/{transaction_id}/status")
def update_transaction_status(
    transaction_id: str,
    data: PortfolioTransactionStatusRequest,
) -> dict[str, object]:
    try:
        payload, warnings = set_portfolio_transaction_status(transaction_id, data.status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**payload, "warnings": warnings}


@router.post("/spot-orders/preview")
def preview_spot_order(data: SpotOrderPreviewRequest) -> dict[str, object]:
    try:
        return create_spot_order_preview(data.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/fee-fuel/preview")
def preview_fee_fuel(data: FeeFuelPreviewRequest) -> dict[str, object]:
    try:
        return create_fee_fuel_preview(data.budget_quote)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/spot-orders/{intent_id}")
def spot_order_status(intent_id: str) -> dict[str, object]:
    try:
        return get_spot_order_intent(intent_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/spot-orders/{intent_id}/execute")
def execute_spot_order(
    intent_id: str,
    data: SpotOrderExecuteRequest,
    request: Request,
) -> dict[str, object]:
    del data
    try:
        service_status = get_service_status()
    except RuntimeError:
        service_status = None
    if service_status is not None and not service_status.running:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Scrooge runtime is offline. A real Spot order cannot be delivered safely.",
        )
    requested_by = request_auth_actor(request)
    try:
        return queue_spot_order_intent(intent_id, requested_by=requested_by)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/office-transfers")
def execute_office_transfer(
    data: TreasuryTransferRequest,
    request: Request,
) -> dict[str, object]:
    if not treasury_transfer_enabled():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Treasury Office transfers are disabled by the safety switch.",
        )
    try:
        service_status = get_service_status()
    except RuntimeError:
        service_status = None
    if service_status is not None and not service_status.running:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Scrooge runtime is offline. A real Treasury transfer cannot be delivered safely.",
        )
    if data.direction == "to_office":
        try:
            snapshot, _ = load_portfolio_snapshot()
        except OSError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if data.cash_bucket == "retained":
            reserve_key = "vault_reserve_retained"
        elif data.cash_bucket == "mixed" or data.use_protected_cash:
            reserve_key = "vault_reserve_available"
        else:
            reserve_key = "vault_reserve_spendable"
        reserve_limit = float(snapshot["summary"].get(reserve_key) or 0.0)
        available = min(
            reserve_limit,
            float(snapshot["exchange"].get("usdt_free") or 0.0),
        )
        if data.quantity > available + 0.00000001:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Only ${available:,.2f} USDT is currently transferable from Treasury.",
            )
    transfer_ref = uuid.uuid4().hex
    requested_by = request_auth_actor(request)
    try:
        return enqueue_control_command(
            action="treasury_transfer",
            requested_by=requested_by,
            payload={
                "direction": data.direction,
                "quantity": data.quantity,
                "transfer_ref": transfer_ref,
                "use_protected_cash": data.use_protected_cash,
                "cash_bucket": data.cash_bucket,
            },
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
