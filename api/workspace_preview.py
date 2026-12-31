"""Standalone SaaS read API. Never mounted on the single-owner application."""

import asyncio
import hashlib
import re
import secrets
from collections.abc import Callable
from contextlib import contextmanager
from uuid import UUID

import psycopg
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from api.workspace_books import read_books
from api.workspace_settings import InvalidSettings, read_settings
from core.spot_book_projection import InvalidLedger


COOKIE = "__Host-scrooge_preview"


def issue_session(issuer: psycopg.Connection, verified_owner_id: str) -> str:
    """Trusted fixture/identity service only; the preview role cannot issue sessions."""
    token = secrets.token_urlsafe(32)
    issuer.execute(
        "INSERT INTO tenancy.preview_sessions(token_digest, owner_id) VALUES (%s, %s)",
        (hashlib.sha256(token.encode()).hexdigest(), verified_owner_id),
    )
    return token


def _digest(token: str | None) -> str:
    if not token or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        raise HTTPException(401, "Invalid session")
    return hashlib.sha256(token.encode()).hexdigest()


def create_preview_app(connect: Callable[[], psycopg.Connection], *, origin: str) -> FastAPI:
    """connect must return a new connection using only the scrooge_preview role."""
    if not origin.startswith("https://") or origin.endswith("/"):
        raise ValueError("Specify the exact HTTPS browser origin")
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def private_response(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        return response

    @contextmanager
    def session_db(token: str | None):
        digest = _digest(token)
        try:
            with connect() as db, db.transaction():
                db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                if not db.execute("""
                    SELECT row_security_active('tenancy.preview_sessions')
                       AND row_security_active('tenancy.workspaces')
                       AND row_security_active('tenancy.exchange_accounts')
                       AND row_security_active('books.futures_contracts')
                       AND row_security_active('books.strategy_settings')
                       AND row_security_active('books.futures_trades')
                       AND row_security_active('books.futures_exits')
                       AND row_security_active('books.futures_marks')
                       AND row_security_active('books.futures_management')
                       AND row_security_active('books.futures_requests')
                       AND row_security_active('books.futures_stops')
                       AND row_security_active('books.futures_funding')
                       AND row_security_active('books.spot_policies')
                       AND row_security_active('books.spot_campaigns')
                       AND row_security_active('books.spot_campaign_actions')
                       AND row_security_active('books.spot_cash_policies')
                       AND row_security_active('books.spot_cash_events')
                       AND row_security_active('books.spot_target_events')
                       AND row_security_active('books.spot_swing_terms')
                       AND row_security_active('books.spot_buybacks')
                       AND row_security_active('books.spot_goal_history')
                       AND row_security_active('books.spot_orders')
                       AND row_security_active('books.spot_order_events')
                       AND row_security_active('books.spot_order_fills')
                       AND row_security_active('books.spot_swings')
                       AND row_security_active('books.portfolio_transactions')
                       AND row_security_active('books.preferences')
                       AND NOT pg_has_role(current_user, 'scrooge_directory', 'MEMBER')
                       AND NOT pg_has_role(current_user, 'scrooge_session_issuer', 'MEMBER')
                """).fetchone()[0]:
                    raise HTTPException(503, "Workspace unavailable")
                db.execute("SELECT set_config('scrooge.session_digest', %s, true)", (digest,))
                yield db, digest
        except (psycopg.Error, InvalidLedger, InvalidSettings):
            raise HTTPException(503, "Workspace unavailable") from None

    def load(token: str | None, account: str | None = None) -> dict:
        with session_db(token) as (db, digest):
            rows = db.execute("""
                SELECT w.workspace_id, a.account_id,
                    (SELECT count(*) FROM books.futures_positions f
                     WHERE f.account_id = a.account_id AND f.closed_at IS NULL),
                    (SELECT count(*) FROM books.materialized_swings s
                     WHERE s.account_id = a.account_id AND s.closed_at IS NULL)
                FROM tenancy.preview_sessions p
                JOIN tenancy.workspaces w USING (owner_id)
                LEFT JOIN tenancy.exchange_accounts a ON a.workspace_id = w.workspace_id AND a.active
                WHERE p.token_digest = %s AND p.expires_at > statement_timestamp() AND w.active
                ORDER BY a.account_id
            """, (digest,)).fetchall()
        if not rows:
            raise HTTPException(401, "Invalid session")
        accounts = [
            {"account_id": str(key), "office": {"open_trades": trades},
             "treasury": {"open_bargains": bargains}}
            for _, key, trades, bargains in rows if key is not None
        ]
        if account is not None:
            for entry in accounts:
                if entry["account_id"] == account:
                    return entry
            raise HTTPException(404, "Account unavailable")
        return {"workspace_id": str(rows[0][0]), "accounts": accounts}

    @app.get("/api/workspace")
    def workspace(request: Request):
        return load(request.cookies.get(COOKIE))

    @app.get("/api/accounts/{account_id}")
    def account(request: Request, account_id: str):
        return load(request.cookies.get(COOKIE), account_id)

    @contextmanager
    def account_db(request: Request, account_id: str):
        with session_db(request.cookies.get(COOKIE)) as (db, _):
            if not db.execute("SELECT 1 FROM tenancy.workspaces").fetchone():
                raise HTTPException(401, "Invalid session")
            try:
                key = UUID(account_id)
            except ValueError:
                raise HTTPException(404, "Account unavailable") from None
            if not db.execute("SELECT 1 FROM tenancy.exchange_accounts WHERE account_id = %s", (key,)).fetchone():
                raise HTTPException(404, "Account unavailable")
            yield db, key

    @app.get("/api/accounts/{account_id}/books")
    def books(request: Request, account_id: str, limit: int = Query(50, ge=1, le=100),
              offset: int = Query(0, ge=0)):
        with account_db(request, account_id) as (db, key):
            return read_books(db, key, limit=limit, offset=offset)

    @app.get("/api/accounts/{account_id}/settings")
    def settings(request: Request, account_id: str,
                 revision: int | None = Query(None, ge=1, le=9223372036854775807)):
        with account_db(request, account_id) as (db, key):
            snapshot = read_settings(db, key, revision)
            if snapshot is None:
                raise HTTPException(404, "Account unavailable")
            return snapshot

    @app.get("/api/preferences")
    def preferences(request: Request):
        with session_db(request.cookies.get(COOKIE)) as (db, _):
            row = db.execute("""
                SELECT daily_report_enabled, notifications_enabled FROM tenancy.workspaces
                LEFT JOIN books.preferences USING (workspace_id)
            """).fetchone()
            if not row:
                raise HTTPException(401, "Invalid session")
            return {"daily_report_enabled": row[0], "notifications_enabled": row[1]}

    @app.post("/api/auth/logout")
    def logout(request: Request):
        if request.headers.get("origin") != origin:
            raise HTTPException(403, "Invalid origin")
        with session_db(request.cookies.get(COOKIE)) as (db, digest):
            db.execute("DELETE FROM tenancy.preview_sessions WHERE token_digest = %s", (digest,))
        response = Response(status_code=204)
        response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
        return response

    @app.websocket("/ws/workspace")
    async def stream(socket: WebSocket):
        if socket.headers.get("origin") != origin:
            await socket.close(code=1008)
            return
        token = socket.cookies.get(COOKIE)
        try:
            snapshot = await run_in_threadpool(load, token)
            await socket.accept()
            while True:
                await socket.send_json(snapshot)
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=5)
                    if message["type"] == "websocket.disconnect":
                        return
                    if message.get("text") != "refresh":
                        await socket.close(code=1008)
                        return
                except asyncio.TimeoutError:
                    pass
                snapshot = await run_in_threadpool(load, token)
        except HTTPException as exc:
            await socket.close(code=1011 if exc.status_code == 503 else 1008)
        except WebSocketDisconnect:
            return

    return app
