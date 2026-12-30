import io
import json
import unittest
from unittest.mock import patch

from api.services import portfolio_service as service
from core.spot_buyback import record_goal


class SpotMapTests(unittest.TestCase):
    def test_closed_history_excludes_future_candles(self):
        rows = [[0, "11", "13", "10", "12", 0, ts] for ts in [99, 110, 211]]
        with patch.object(service.urllib.request, "urlopen",
                          return_value=io.BytesIO(json.dumps(rows).encode())) as request:
            history = service._spot_closes("SOLUSDT", 100, 210)
        self.assertIn("endTime=210", request.call_args.args[0])
        self.assertEqual(history["closes"], [dict(at=110,price=12,open=11,high=13,low=10)])

    def test_events_survive_price_outage_and_mobile_needs_no_history(self):
        swing = dict(account_key=service.DEFAULT_ACCOUNT_KEY, status="closed",
                     asset_symbol="SOL", quote_symbol="USDT", reference_state={})
        fills = [dict(side="sell", executed_at_ms=100, price=10),
                 dict(side="buy", executed_at_ms=300, price=9)]
        with patch.object(service, "load_spot_swing", return_value=swing), \
                patch.object(service, "list_spot_swing_executions", return_value=fills), \
                patch.object(service, "_spot_closes", side_effect=TimeoutError) as fetch:
            mobile = service.spot_bargain_map("demo")
            fetch.assert_not_called()
            desktop = service.spot_bargain_map("demo", history=True)
            fetch.assert_called_once_with("SOLUSDT", 100, 300)
        self.assertTrue(desktop["history_unavailable"])
        self.assertEqual(mobile["events"], desktop["events"])

    def test_only_observed_changes_recorded_until_arm(self):
        old = dict(phase="Adaptive", as_of=100, goal=3)
        same = record_goal(old, dict(old, as_of=200))
        armed = record_goal(same, dict(phase="Armed", as_of=300, goal=None, arm_goal=-1))
        peak = record_goal(armed, dict(armed, as_of=400, peak=12))
        self.assertEqual(peak["goal_history"], [dict(at=100, goal=3), dict(at=300, goal=-1)])
        self.assertNotIn("goal_history", old)
