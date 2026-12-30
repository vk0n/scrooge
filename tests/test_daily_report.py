import json
import sys
import tempfile
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

from fastapi import HTTPException, Response
from core.runtime_db import (
    append_event_record, append_trade_history_row, bootstrap_runtime_db,
    create_spot_swing, upsert_portfolio_daily_snapshot,
)
from routes.notifications import get_daily_report
from services import daily_report as daily


class DailyReportTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.sqlite3"
        bootstrap_runtime_db(path=self.path)
        self.day = date(2026, 12, 29)
        self.now = datetime(2026, 12, 30, 6, tzinfo=UTC)

    def report(self):
        return daily.build_report(self.day, self.path)

    def mark(self, day, value, capital, edge, verified=True):
        upsert_portfolio_daily_snapshot({
            "snapshot_date": day.isoformat(), "total_value": value, "invested_capital": capital,
            "strategy_vs_hodl": edge, "strategy_vs_hodl_excludes_manual": verified,
            "captured_at_ms": int(datetime(day.year, day.month, day.day, 23, 59, tzinfo=UTC).timestamp()*1000),
        }, path=self.path)

    def test_utc_activity_and_push_privacy(self):
        for ts, pnl in [("29 00:00:00", 271.23), ("29 23:59:59", -11), ("30 00:00:00", 3000)]:
            append_trade_history_row({"exit_time":"2026-12-"+ts, "net_pnl":pnl, "fee":2}, path=self.path)
        for i, (start, end) in enumerate([(28,29),(29,30),(29,None),(30,None)]):
            create_spot_swing({"swing_id":str(i),"asset_symbol":"ETH","origin_side":"sell",
                               "opened_at":f"2026-12-{start} 00:00:00",
                               "closed_at":f"2026-12-{end} 00:00:00" if end else None,
                               "status":"closed" if end else "open"},path=self.path)
        append_event_record({"ts":"2026-12-29 23:00:00","level":"ERROR","code":"private_code",
                             "ui_message":"Private $500"},path=self.path)
        self.mark(self.day - daily.DAY, 10000, 9800, 40)
        self.mark(self.day, 10125, 9900, 55)
        r = self.report()
        self.assertEqual(r["office"],dict(opened=0,closed=2,wins=1,losses=1,fees=4,net=260.23))
        vault = r["treasury"]
        self.assertEqual([vault[k] for k in ("opened","closed","active","change","change_pct","hodl_edge_change")],
                         [2,1,2,125,1.25,15])
        self.assertTrue(vault["capital_changed"])
        push = daily.notification(r)
        self.assertIn("+1.25%",push["body"])
        self.assertIn("1 alert",push["body"])
        self.assertEqual(push["url"],"/dashboard?daily=2026-12-29")
        for sensitive in ("$", "private_code","10125","260.23","Private"):
            self.assertNotIn(sensitive,json.dumps(push))

    def test_open_without_close_counts_only_on_entry_day(self):
        for ts in ("28 23:59:59", "29 00:00:00", "30 00:00:00"):
            append_event_record({"ts": "2026-12-" + ts, "code": "trade_opened"}, path=self.path)
        report = self.report()
        self.assertEqual(report["office"]["opened"], 1)
        self.assertEqual(report["office"]["net"], 0)
        body = daily.notification(report)["body"]
        self.assertEqual(body, "Office: 1 Trade opened\nTreasury: change unavailable")
        self.assertNotIn("0 closed", body)
        self.assertNotIn("Bargains", body)

    def test_missing_and_legacy_marks(self):
        self.mark(self.day, 100, 0, 30)
        self.assertIsNone(self.report()["treasury"]["change"])
        self.mark(self.day-daily.DAY, 0, 0, 10, False)
        r = self.report()
        self.assertIsNone(r["treasury"]["hodl_edge_change"])
        self.assertIsNone(r["treasury"]["change_pct"])
        self.assertNotIn("%",daily.notification(r)["body"])

    def test_incomplete_day_rejected(self):
        with self.assertRaises(HTTPException) as exc:
            get_daily_report(Response(), datetime.now(UTC).date())
        self.assertEqual(exc.exception.status_code,422)

    def test_delivery_retries_only_failed_device_and_observes_kyiv_dst(self):
        push = daily.push_service
        devices=[{"endpoint":"device1"},{"endpoint":"device2"}]
        with patch.object(push,"PUSH_ENABLED",True), patch.object(push,"load_push_subscriptions",return_value=devices), \
                patch.object(push,"send_daily_push",side_effect=[True,False,True,True,True]) as send:
            daily.deliver_due(self.now-timedelta(seconds=1),self.path)
            send.assert_not_called()
            daily.deliver_due(self.now,self.path)
            daily.deliver_due(self.now+timedelta(minutes=1),self.path)
            self.assertEqual(send.call_count,2)
            daily.deliver_due(self.now+timedelta(minutes=5),self.path)
            self.assertEqual(send.call_count,3)
            self.assertEqual(send.call_args.args[0],devices[1])
            summer=datetime(2027,7,5,5,tzinfo=UTC)
            daily.deliver_due(summer+timedelta(hours=1),self.path)
            self.assertEqual(send.call_count,3)
            daily.deliver_due(summer,self.path)
            self.assertEqual(send.call_count,5)
