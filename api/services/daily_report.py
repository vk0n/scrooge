from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from core.runtime_db import read_runtime_db, runtime_db_path
from . import push_service

KYIV = ZoneInfo("Europe/Kyiv")
DAY = timedelta(days=1)
logger = logging.getLogger("scrooge.daily")


def build_report(day: date, path: Path | None = None) -> dict:
    start = int(datetime.combine(day, time.min, UTC).timestamp() * 1000)
    end = start + 86_400_000
    previous = (day - DAY).isoformat()
    with read_runtime_db(path) as db:
        office = dict(db.execute("""
            SELECT count(*) AS closed, count(net_pnl) AS priced,
                   coalesce(sum(net_pnl), 0) AS net, count(fee) AS with_fee,
                   coalesce(sum(fee), 0) AS fees,
                   count(*) FILTER (WHERE net_pnl > 0) AS wins,
                   count(*) FILTER (WHERE net_pnl < 0) AS losses
            FROM trade_history
            WHERE sort_ts_ms >= ? AND sort_ts_ms < ? AND exit_time IS NOT NULL
        """, (start, end)).fetchone())
        office["opened"] = db.execute("""
            SELECT count(*) FROM event_history
            WHERE code = 'trade_opened' AND sort_ts_ms >= ? AND sort_ts_ms < ?
        """, (start, end)).fetchone()[0]
        if office.pop("priced") != office["closed"]:
            office["net"] = None
        if office.pop("with_fee") != office["closed"]:
            office["fees"] = None
        flow = dict(db.execute("""
            SELECT count(*) FILTER (WHERE opened_at_ms >= :start) AS opened,
                   count(*) FILTER (WHERE closed_at_ms >= :start AND closed_at_ms < :end) AS closed,
                   count(*) FILTER (WHERE closed_at_ms IS NULL OR closed_at_ms >= :end) AS active
            FROM spot_swings WHERE account_key = 'manual_spot' AND opened_at_ms < :end
        """, {"start": start, "end": end}).fetchone())
        marks = {r["snapshot_date"]: r for r in db.execute("""
            SELECT snapshot_date, captured_at_ms, total_value, invested_capital, payload_json
            FROM portfolio_daily_snapshots WHERE account_key='manual_spot' AND snapshot_date IN (?,?)
        """, (previous, day.isoformat()))}
        alerts = [dict(r) for r in db.execute("""
            SELECT code, count(*) AS count FROM event_history
            WHERE sort_ts_ms >= ? AND sort_ts_ms < ? AND lower(level) IN ('warning','warn','error','critical')
            GROUP BY code ORDER BY count DESC, code
        """, (start, end))]

    before, after = marks.get(previous), marks.get(day.isoformat())
    change = percent = edge = None
    if before and after:
        change = after["total_value"] - before["total_value"]
        if before["total_value"] > 0:
            percent = change * 100 / before["total_value"]
        a, b = (json.loads(r["payload_json"]) for r in (before, after))
        if all(p.get("strategy_vs_hodl_excludes_manual") is True and
               isinstance(p.get("strategy_vs_hodl"), (int, float)) for p in (a, b)):
            edge = b["strategy_vs_hodl"] - a["strategy_vs_hodl"]
    return {
        "date": day.isoformat(), "office": office, "alerts": alerts,
        "treasury": {
            **flow, "value": after["total_value"] if after else None,
            "change": change, "change_pct": percent, "hodl_edge_change": edge,
            "capital_changed": bool(before and after and before["invested_capital"] != after["invested_capital"]),
            "previous_ms": before["captured_at_ms"] if before else None,
            "latest_ms": after["captured_at_ms"] if after else None,
        },
    }


def notification(report: dict) -> dict:
    day = report["date"]
    vault = report["treasury"]
    pct = vault["change_pct"]
    changes = f"value {pct:+.2f}%" if pct is not None else "change unavailable"
    if vault["capital_changed"]:
        changes += " incl. capital changes"
    alerts = sum(item["count"] for item in report["alerts"])
    sections = []
    for label, noun, activity in (("Office", "Trade", report["office"]), ("Treasury", "Bargain", vault)):
        counts = [f"{activity[key]} {noun}{'s' if activity[key] != 1 else ''} {key}"
                  for key in ("closed", "opened") if activity[key]]
        if label == "Treasury":
            counts.insert(0, changes)
        if counts:
            sections.append(f"{label}: {', '.join(counts)}")
    body = "\n".join(sections)
    if alerts:
        body += f" · {alerts} alert{'s' if alerts != 1 else ''}"
    return {"title": f"Scrooge · Daily Report · {day} UTC", "body": body,
            "tag": f"daily-{day}", "url": f"/dashboard?daily={day}"}


def deliver_due(now: datetime, path: Path | None = None) -> None:
    if not push_service.PUSH_ENABLED or now.astimezone(KYIV).hour != 8:
        return
    subscriptions = push_service.load_push_subscriptions()
    if not subscriptions:
        return
    day = now.astimezone(UTC).date() - DAY
    receipts = (path or runtime_db_path()).with_name("daily_push.sqlite3")
    payload = None
    # Per-device leases coordinate API workers without locking the trading database.
    with closing(sqlite3.connect(receipts)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS deliveries (
            day TEXT, device TEXT, retry_at INTEGER, PRIMARY KEY(day,device))""")
        with db:
            db.execute("DELETE FROM deliveries WHERE day < ?", ((day - 7 * DAY).isoformat(),))
        for sub in subscriptions:
            device = hashlib.sha256(sub["endpoint"].encode()).hexdigest()
            key = (day.isoformat(), device)
            ts = int(now.timestamp())
            if db.execute("SELECT 1 FROM deliveries WHERE day=? AND device=? AND (retry_at IS NULL OR retry_at>?)",
                          (*key, ts)).fetchone():
                continue
            if payload is None:
                payload = notification(build_report(day, path))
            with db:
                lease = db.execute("""INSERT INTO deliveries VALUES (?,?,?)
                    ON CONFLICT(day,device) DO UPDATE SET retry_at=excluded.retry_at
                    WHERE deliveries.retry_at <= ?""", (*key, ts + 300, ts))
            if lease.rowcount and push_service.send_daily_push(sub, payload):
                with db:
                    db.execute("UPDATE deliveries SET retry_at=NULL WHERE day=? AND device=?", key)


async def daily_worker() -> None:
    if os.getenv("SCROOGE_DAILY_REPORT_ENABLED", "0") != "1" or os.getenv("SCROOGE_RUNTIME_MODE") == "backtest":
        return
    while True:
        try:
            await asyncio.to_thread(deliver_due, datetime.now(UTC))
        except Exception:
            logger.exception("daily_report_failed")
        await asyncio.sleep(60 - datetime.now(UTC).second)
