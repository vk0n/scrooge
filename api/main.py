from __future__ import annotations

import logging
import os
import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from routes.auth import router as auth_router
from routes.config import router as config_router
from routes.chart import router as chart_router
from routes.control import router as control_router
from routes.health import router as health_router
from routes.history import router as history_router
from routes.ledger import router as ledger_router
from routes.notifications import router as notifications_router
from routes.portfolio import router as portfolio_router
from routes.status import router as status_router
from routes.ws import router as ws_router
from services.auth_service import require_http_auth
from services.daily_report import daily_worker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = asyncio.create_task(daily_worker())
    try:
        yield
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


app = FastAPI(title="Scrooge Control API", version="0.1.0", lifespan=lifespan)

_cors_origins_env = os.getenv("SCROOGE_GUI_CORS_ORIGINS", "")
if _cors_origins_env.strip():
    allowed_origins = [origin.strip() for origin in _cors_origins_env.split(",") if origin.strip()]
else:
    allowed_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

app.include_router(health_router, prefix="/health", tags=["health"])
app.include_router(auth_router, prefix="/api/auth", tags=["auth"])
app.include_router(status_router, prefix="/api/status", tags=["status"], dependencies=[Depends(require_http_auth)])
app.include_router(history_router, prefix="/api/history", tags=["history"], dependencies=[Depends(require_http_auth)])
app.include_router(ledger_router, prefix="/api/ledger", tags=["ledger"], dependencies=[Depends(require_http_auth)])
app.include_router(notifications_router, prefix="/api/notifications", tags=["notifications"], dependencies=[Depends(require_http_auth)])
app.include_router(portfolio_router, prefix="/api/portfolio", tags=["portfolio"], dependencies=[Depends(require_http_auth)])
app.include_router(config_router, prefix="/api/config", tags=["config"], dependencies=[Depends(require_http_auth)])
app.include_router(chart_router, prefix="/api/chart", tags=["chart"], dependencies=[Depends(require_http_auth)])
app.include_router(control_router, prefix="/api/control", tags=["control"])
app.include_router(ws_router, prefix="/ws", tags=["ws"])


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "scrooge-control-api", "status": "ok"}
